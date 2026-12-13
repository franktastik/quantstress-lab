"""Fit zero-mean volatility models on calibration data and freeze coefficients."""

from dataclasses import dataclass, replace
import math

from arch.univariate import ConstantVariance, GARCH, Normal, StudentsT, ZeroMean
import numpy as np
from numpy.typing import NDArray
from quantrisk.risk import normal_risk_from_moments

from .backtest import Forecast


FAMILIES = ("normal", "student_t")


@dataclass(frozen=True)
class VolatilityFit:
    family: str
    dependence: str
    observations: int
    status: str
    message: str
    optimizer_flag: int | None = None
    parameters: dict[str, float] | None = None
    scale_usd: float | None = None
    first_variance: float | None = None
    validation_nll_usd: float | None = None


def _distribution(family: str):
    return {"normal": Normal, "student_t": StudentsT}[family]()


def _innovation_parameters(fit: VolatilityFit) -> list[float]:
    return [fit.parameters["nu"]] if fit.family == "student_t" else []


def fit_volatility(calibration: NDArray[np.float64], family: str, dependence: str) -> VolatilityFit:
    """Scale fixed-window losses by their RMS and fit using a unit backcast."""
    attempt = VolatilityFit(family, dependence, len(calibration), "invalid_calibration", "")
    if not np.all(np.isfinite(calibration)) or not np.any(calibration):
        return replace(attempt, message="Calibration must contain finite losses and at least one nonzero loss.")
    peak = float(np.max(np.abs(calibration)))
    scale = peak * math.sqrt(float(np.mean((calibration / peak) ** 2)))
    if not math.isfinite(scale) or scale <= 0:
        return replace(attempt, message="Calibration RMS is not representable.")

    volatility = GARCH(p=1, o=0, q=1) if dependence == "garch" else ConstantVariance()
    model = ZeroMean(calibration / scale, volatility=volatility, distribution=_distribution(family), rescale=False)
    try:
        result = model.fit(
            update_freq=0, disp="off", show_warning=False, backcast=1.0,
            options={"maxiter": 500, "ftol": 1e-9},
        )
        flag = int(result.convergence_flag)
        attempt = replace(attempt, scale_usd=scale, optimizer_flag=flag, message=str(result.optimization_result.message))
        if flag != 0:
            return replace(attempt, status="optimizer_failed")
        values = {name: float(value) for name, value in result.params.items()}
        first = float(result.forecast(horizon=1, reindex=False).variance.iloc[-1, 0])
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        return replace(attempt, status="fit_error", message=str(exc))

    if not all(map(math.isfinite, values.values())) or not math.isfinite(first) or first <= 0:
        return replace(attempt, status="invalid_model", message="Parameters or initial variance are invalid.")
    if dependence == "garch" and (
        values["omega"] <= 0
        or min(values["alpha[1]"], values["beta[1]"]) < 0
        or values["alpha[1]"] + values["beta[1]"] > 1 + 1e-8
    ):
        return replace(attempt, status="invalid_model", message="GARCH parameters violate fit constraints.")
    return replace(attempt, status="converged", parameters=values, first_variance=first)


def forecast_variances(fit: VolatilityFit, realized: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return one-step variances in scaled units, updating after each forecast."""
    if fit.status != "converged":
        raise ValueError("A converged fit is required.")
    if fit.dependence == "iid":
        return np.full(len(realized), fit.first_variance)
    omega, alpha, beta = (fit.parameters[key] for key in ("omega", "alpha[1]", "beta[1]"))
    path = np.empty(len(realized))
    variance = fit.first_variance
    with np.errstate(over="ignore", invalid="ignore"):
        for index in range(len(realized)):
            path[index] = variance
            if index + 1 < len(realized):
                last = realized[index] / fit.scale_usd
                variance = omega + alpha * last**2 + beta * variance
    if not np.all(np.isfinite(path)) or np.any(path <= 0):
        raise ValueError("The fixed-parameter variance path became nonpositive or nonfinite.")
    return path


def score_validation(fit: VolatilityFit, validation: NDArray[np.float64]) -> VolatilityFit:
    """Compare predictive densities in USD on the period preceding evaluation."""
    if fit.status != "converged":
        return fit
    try:
        variance = forecast_variances(fit, validation)
        log_density = _distribution(fit.family).loglikelihood(
            _innovation_parameters(fit), validation / fit.scale_usd, variance, individual=True,
        )
        nll = math.log(fit.scale_usd) - float(np.mean(log_density))
        if math.isfinite(nll):
            return replace(fit, validation_nll_usd=nll)
    except (ValueError, ArithmeticError) as exc:
        return replace(fit, status="validation_failed", message=str(exc))
    return replace(fit, status="validation_failed", message="Nonfinite predictive log density.")


def risk_forecasts(
    fit: VolatilityFit, variances: NDArray[np.float64], losses: NDArray[np.float64],
    fit_end: int, evaluation_start: int, confidence: float,
) -> tuple[Forecast, ...]:
    if fit.family == "normal":
        normal = normal_risk_from_moments(0, 1, confidence, observations=fit.observations)
        var, es = normal.var, normal.expected_shortfall
    else:
        distribution = _distribution(fit.family)
        parameters = _innovation_parameters(fit)
        tail_probability = 1 - confidence
        cutoff = float(distribution.ppf(tail_probability, parameters))
        var = -cutoff
        es = -distribution.partial_moment(1, cutoff, parameters) / tail_probability
    with np.errstate(over="ignore", invalid="ignore"):
        sigma_usd = np.sqrt(variances[evaluation_start - fit_end:]) * fit.scale_usd
        vars_usd, es_usd = sigma_usd * var, sigma_usd * es
    if not np.all(np.isfinite(vars_usd)) or not np.all(np.isfinite(es_usd)):
        raise ValueError("The fitted model produced nonfinite VaR or Expected Shortfall.")
    return tuple(
        Forecast(period, fit.dependence, fit_end - fit.observations, fit_end, float(loss), float(v), float(e), bool(loss > v))
        for period, (loss, v, e) in enumerate(
            zip(losses[evaluation_start:], vars_usd, es_usd, strict=True), start=evaluation_start,
        )
    )
