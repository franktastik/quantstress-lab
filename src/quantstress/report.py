"""Write portable, auditable artifacts from the actual experiment results."""

from dataclasses import asdict
import csv
from importlib.metadata import PackageNotFoundError, distribution
import json
import math
from pathlib import Path
import platform

import numpy as np
import quantrisk

from . import __version__
from .backtest import kupiec_coverage, walk_forward
from .historical import DAY, load_historical, utc_text
from .scenarios import ASSETS, CORRELATION, EXPOSURES_USD, SHOCK_SCALES, RETURN_BOUND, generate_scenarios


def _summarize_models(forecasts, confidence):
    models = []
    for model in ("historical", "normal", "ewma_normal"):
        rows = [row for row in forecasts if row.model == model]
        coverage = kupiec_coverage(sum(row.exception for row in rows), len(rows), confidence)
        models.append({
            "model": model,
            **asdict(coverage),
            "expected_exceptions": len(rows) * (1 - confidence),
            "mean_var_usd": float(np.mean([row.var for row in rows])),
            "mean_expected_shortfall_usd": float(np.mean([row.expected_shortfall for row in rows])),
        })
    return models


def _versions():
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "quantrisk": getattr(quantrisk, "__version__", "unknown"),
        "quantstress_lab": __version__,
    }


def _installed_engine_commit():
    try:
        origin = distribution("quantrisk").read_text("direct_url.json")
    except PackageNotFoundError:
        return None
    return json.loads(origin or "{}").get("vcs_info", {}).get("commit_id")


MODEL_TABLE = (
    "| Model | Forecasts | Exceptions | Expected exceptions | Exception rate | Kupiec LR | Asymptotic p-value | Mean VaR (USD) | Mean ES (USD) |",
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
)


def _model_table_rows(models):
    for model in models:
        yield (
            f"| {model['model']} | {model['observations']} | {model['exceptions']} | "
            f"{model['expected_exceptions']:.2f} | {model['observed_exception_rate']:.2%} | "
            f"{model['likelihood_ratio']:.4f} | {model['asymptotic_p_value']:.4g} | "
            f"{model['mean_var_usd']:.2f} | {model['mean_expected_shortfall_usd']:.2f} |"
        )


def run_experiment(
    output: str | Path, *, periods: int = 1500, window: int = 500, seed: int = 42,
    confidence: float = 0.99, decay: float = 0.94, degrees_of_freedom: float = 5.0,
) -> dict:
    """Run and save one experiment; overwrites only the four named report files."""
    scenarios = generate_scenarios(periods, seed, degrees_of_freedom)
    forecasts = walk_forward(scenarios.losses(), window, confidence, decay)
    models = _summarize_models(forecasts, confidence)
    summary = {
        "schema_version": "1.0",
        "experiment": "chronological_one_observation_risk_comparison",
        "data_kind": "synthetic",
        "units": "USD loss; positive means loss, negative means gain",
        "horizon": "one synthetic observation; no calendar frequency assumed",
        "seed": seed,
        "periods": periods,
        "training_window": window,
        "confidence": confidence,
        "nominal_rolling_tail_observations": window * (1 - confidence),
        "ewma_decay": decay,
        "exposure_policy": "constant signed dollar exposures for every observation; no compounding, trading or rebalance cost model",
        "assets": list(ASSETS),
        "signed_exposures_usd": list(EXPOSURES_USD),
        "generator": {
            "pre_cap_shock_distribution": "multivariate Student-t with variance-normalized innovations",
            "degrees_of_freedom": degrees_of_freedom,
            "latent_correlation": CORRELATION,
            "pre_cap_scales": SHOCK_SCALES,
            "return_cap": RETURN_BOUND,
            "return_cap_policy": "winsorize simple returns at +/-95%; final returns are not exact Student-t",
            "capped_components": scenarios.capped_components,
            "stress_volatility_multiplier": 2.5,
            "stress_start": scenarios.stress_start,
            "stress_end_exclusive": scenarios.stress_end_exclusive,
        },
        "versions": _versions(),
        "methodology": {
            "historical": "rolling empirical inverse-CDF VaR and exact fractional-tail ES from quantrisk",
            "normal": "rolling sample mean and sample standard deviation (ddof=1) from quantrisk",
            "ewma_normal": "zero mean; initial variance mean(first window squared losses); recursive past-only updates; Gaussian VaR/ES from quantrisk",
            "exception": "realized_loss > forecast_var (strict inequality)",
            "coverage": "Kupiec unconditional coverage; asymptotic chi-square(1) p-value",
        },
        "limitations": [
            "Synthetic illustrative data; these results provide no evidence of real-market forecasting performance.",
            "Every reported horizon is one observation; no daily or annual risk claim is made.",
            "Only a small number of observations may inform the empirical tail or the exception test.",
            "Kupiec tests exception frequency only; it does not test exception clustering or validate Expected Shortfall.",
            "Failure to reject a model is not proof that the model is correct or safe.",
            "Constant dollar exposures exclude position evolution, fees, funding, collateral and liquidation.",
            "Simple returns are capped at +/-95%, altering the extreme tails of the underlying Student-t fixture; cap counts are recorded in generator metadata.",
        ],
        "models": models,
    }
    target = Path(output)
    target.mkdir(parents=True, exist_ok=True)
    (target / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (target / "forecasts.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(forecasts[0])))
        writer.writeheader()
        writer.writerows(asdict(row) for row in forecasts)
    with (target / "returns.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("observation", *ASSETS))
        writer.writerows((index, *map(float, row)) for index, row in enumerate(scenarios.returns))
    lines = [
        "# QuantStress Lab — synthetic walk-forward experiment", "",
        "**All observations are generated scenarios. These are not measured market results.**", "",
        f"Seed: `{seed}` · observations: {periods} · rolling training window: {window} · confidence: {confidence:.2%}.", "",
        f"Horizon: one synthetic observation. Nominal empirical tail size: {window * (1 - confidence):.3g} observations per rolling window.", "",
        "Dollar exposures are fixed at " + ", ".join(f"{asset}: ${value:,.0f}" for asset, value in zip(ASSETS, EXPOSURES_USD)) + ".", "",
        *MODEL_TABLE,
        *_model_table_rows(models),
    ]
    lines.extend(["", "## Interpretation", "", "Each forecast uses only losses preceding its evaluated observation. The synthetic volatility stress segment is not supplied to any forecasting model. Parameters are fixed before evaluation.", "", "The table describes this seed and these assumptions. A p-value does not rank model usefulness, and a failure to reject unconditional coverage does not validate a model. Expected Shortfall estimates are displayed, but no ES calibration test is implemented.", "", "## Model definitions", ""])
    lines.extend(f"- **{name}**: {definition}." for name, definition in summary["methodology"].items())
    lines.extend(["", "## Limitations", ""])
    lines.extend(f"- {item}" for item in summary["limitations"])
    lines.extend(["", "## Reproduce", "", "```bash", f"python -m quantstress run --seed {seed} --periods {periods} --window {window} --confidence {confidence} --decay {decay} --df {degrees_of_freedom} --output results/demo", "```", "", "`summary.json` records parameters, generator details, software versions and model summaries. `returns.csv` contains the synthetic inputs; `forecasts.csv` records the training interval and realized loss for every forecast.", ""])
    (target / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def run_historical_experiment(
    output: str | Path, *, source: str | Path, manifest: str | Path, exposures: dict[str, float],
    window: int = 500, confidence: float = 0.99, decay: float = 0.94,
) -> dict:
    """Compare the same baseline models using verified, dated USD returns."""
    target = Path(output)
    inputs = {Path(source).resolve(), Path(manifest).resolve()}
    if any((target / name).resolve() in inputs for name in ("summary.json", "forecasts.csv", "returns.csv", "report.md")):
        raise ValueError("input would be overwritten by a report artifact; choose a different output directory")

    history = load_historical(source, manifest)
    if set(exposures) != set(history.assets) or not all(math.isfinite(value) for value in exposures.values()):
        raise ValueError("specify one finite signed USD exposure per manifest asset")
    signed_usd = [exposures[asset] for asset in history.assets]
    with np.errstate(over="ignore", invalid="ignore"):
        losses = -(history.returns @ np.asarray(signed_usd))
    forecasts = walk_forward(losses, window, confidence, decay)
    models = _summarize_models(forecasts, confidence)
    realized = history.realized_at
    meta = history.provenance
    conversion = (
        "adjacent close ratio minus one; first close has no return"
        if meta["value_kind"] == "price" else "use input decimal simple returns unchanged"
    )
    versions = _versions()
    versions["quantrisk_commit"] = _installed_engine_commit()
    summary = {
        "schema_version": "1.0",
        "experiment": "chronological_one_observation_risk_comparison",
        "data_kind": "observed",
        "units": "USD loss; positive means loss, negative means gain",
        "horizon": "one UTC day",
        "periods": len(realized),
        "training_window": window,
        "confidence": confidence,
        "nominal_rolling_tail_observations": window * (1 - confidence),
        "ewma_decay": decay,
        "assets": list(history.assets),
        "signed_exposures_usd": signed_usd,
        "exposure_policy": "fixed signed USD exposures per interval; no compounding or modeled rebalancing trades",
        "returns_transformation": conversion,
        "provenance": meta,
        "coverage": {
            "first_return_utc": utc_text(realized[0]),
            "last_return_utc": utc_text(realized[-1]),
            "initial_training_end_utc": utc_text(realized[window - 1]),
            "first_evaluation_utc": utc_text(realized[window]),
            "last_evaluation_utc": utc_text(realized[-1]),
        },
        "versions": versions,
        "models": models,
    }

    target.mkdir(parents=True, exist_ok=True)
    (target / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (target / "forecasts.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*asdict(forecasts[0]), "forecast_origin_utc", "realization_utc"])
        writer.writeheader()
        for row in forecasts:
            timestamp = realized[row.period]
            writer.writerow({
                **asdict(row),
                "forecast_origin_utc": utc_text(timestamp - DAY),
                "realization_utc": utc_text(timestamp),
            })
    with (target / "returns.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("period_start_utc", "realization_utc", *history.assets))
        writer.writerows(
            (utc_text(timestamp - DAY), utc_text(timestamp), *map(float, row))
            for timestamp, row in zip(realized, history.returns)
        )

    split = summary["coverage"]
    lines = [
        "# QuantStress Lab — historical walk-forward results", "",
        f"Observed daily {meta['currency']} data from [{meta['provider']}]({meta['source_url']}). "
        f"{meta['permitted_use']} [Data license]({meta['license_url']}).", "",
        f"Input observations run from `{meta['first_observation_utc']}` through "
        f"`{meta['last_observation_utc']}`, inclusive. The run uses {len(realized):,} aligned daily returns. "
        "The validator requires complete daily coverage for every asset.", "",
        f"Initial training ends at `{split['initial_training_end_utc']}`. "
        f"Evaluation returns end from `{split['first_evaluation_utc']}` through `{split['last_evaluation_utc']}`.",
        "",
        f"One-day horizon at {confidence:.2%} confidence. Rolling window {window}, EWMA decay {decay:g}, "
        f"and {window * (1 - confidence):.3g} nominal observations in each rolling empirical tail.", "",
        "Fixed USD-equivalent exposures " + ", ".join(
            f"{asset} ${value:,.2f}" for asset, value in zip(history.assets, signed_usd)
        ) + ". The linear loss calculation uses no compounding, transaction costs or rebalancing trades.", "",
        *MODEL_TABLE, *_model_table_rows(models), "",
        "## Provenance and limitations", "",
        f"Retrieved `{meta['retrieved_at_utc']}`. Raw SHA-256 `{meta['raw_sha256']}`.",
        f"{meta['source_transformations']} Lab conversion uses {conversion}.", "",
        "The study assumes observations are available at their recorded UTC close. "
        "The source snapshot gives no publication-latency guarantee. "
        "Model parameters are fixed for the evaluation. "
        "Kupiec tests unconditional VaR exception frequency. It does not test exception clustering or ES calibration.", "",
        "This is a fixed-exposure study using one historical snapshot. Source revisions, intraday risk, execution, "
        "funding, and liquidation are outside the experiment.", "",
    ]
    (target / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return summary
