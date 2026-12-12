"""One-observation forecasts. Every forecast excludes its evaluated loss."""

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np

from quantrisk.risk import historical_risk, normal_risk, normal_risk_from_moments


@dataclass(frozen=True)
class Forecast:
    period: int
    model: str
    training_start: int
    training_end_exclusive: int
    realized_loss: float
    var: float
    expected_shortfall: float
    exception: bool


@dataclass(frozen=True)
class CoverageResult:
    observations: int
    exceptions: int
    expected_exception_rate: float
    observed_exception_rate: float
    likelihood_ratio: float
    asymptotic_p_value: float


def _confidence(value: float) -> None:
    if not math.isfinite(value) or not 0 < value < 1:
        raise ValueError("confidence must be finite and strictly between 0 and 1")


def kupiec_coverage(exceptions: int, observations: int, confidence: float) -> CoverageResult:
    """Unconditional coverage likelihood ratio, with 0*log(0) = 0.

    The chi-square(1) reference is asymptotic. It does not test clustering,
    independence, Expected Shortfall or the economic validity of the model.
    """
    _confidence(confidence)
    if isinstance(observations, bool) or not isinstance(observations, int) or observations < 1:
        raise ValueError("observations must be a positive integer")
    if isinstance(exceptions, bool) or not isinstance(exceptions, int) or not 0 <= exceptions <= observations:
        raise ValueError("exceptions must be an integer in [0, observations]")
    expected_rate = 1 - confidence
    observed_rate = exceptions / observations
    nonexceptions = observations - exceptions
    null_log_likelihood = nonexceptions * math.log(confidence) + exceptions * math.log1p(-confidence)
    fitted_log_likelihood = 0.0
    if exceptions:
        fitted_log_likelihood += exceptions * math.log(observed_rate)
    if nonexceptions:
        fitted_log_likelihood += nonexceptions * math.log1p(-observed_rate)
    statistic = max(0.0, 2 * (fitted_log_likelihood - null_log_likelihood))
    # Avoid a spurious nonzero deviance when complementary probabilities differ
    # by only representation error, e.g. 1 - 0.9 versus 10 / 100.
    if abs(observed_rate - expected_rate) <= 2 * math.ulp(expected_rate):
        statistic = 0.0
    p_value = math.erfc(math.sqrt(statistic / 2))
    return CoverageResult(observations, exceptions, expected_rate, observed_rate, statistic, p_value)


def walk_forward(
    losses: Iterable[float], window: int = 500, confidence: float = 0.99, decay: float = 0.94
) -> tuple[Forecast, ...]:
    """Compare rolling historical/normal models with recursive zero-mean EWMA.

    At index t, rolling models use losses[t-window:t]. EWMA initializes from
    the mean squared loss of the first window (zero-mean convention); it then
    incorporates loss[t] only after forecasting t. Its state uses all past
    observations, not just the rolling window. All forecasts have horizon one
    observation. There is no square-root-of-time scaling or parameter tuning.
    """
    values = np.asarray(list(losses), dtype=float)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError("losses must be a finite one-dimensional sequence")
    if isinstance(window, bool) or not isinstance(window, int) or not 2 <= window < len(values):
        raise ValueError("window must be an integer >= 2 and smaller than the sample size")
    _confidence(confidence)
    if not math.isfinite(decay) or not 0 < decay < 1:
        raise ValueError("decay must be finite and strictly between 0 and 1")
    with np.errstate(over="ignore", invalid="ignore"):
        variance = float(np.mean(values[:window] ** 2))
    output = []
    for period in range(window, len(values)):
        training = values[period - window:period].tolist()
        if not math.isfinite(variance):
            raise ValueError("EWMA variance overflow")
        risks = (
            ("historical", historical_risk(training, confidence), period - window),
            ("normal", normal_risk(training, confidence), period - window),
            ("ewma_normal", normal_risk_from_moments(0.0, math.sqrt(variance), confidence, observations=period), 0),
        )
        loss = float(values[period])
        for model, risk, start in risks:
            output.append(Forecast(period, model, start, period, loss, risk.var, risk.expected_shortfall, loss > risk.var))
        if period + 1 < len(values):
            variance = decay * variance + (1 - decay) * loss * loss
            if not math.isfinite(variance):
                raise ValueError("EWMA variance overflow")
    return tuple(output)
