"""Chronological research comparison for QS-003 and its portable artifacts."""

import csv
from dataclasses import asdict, replace
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np

from .backtest import Forecast, kupiec_coverage, walk_forward
from .diagnostics import exception_independence
from .historical import DAY, load_historical, utc_text
from .report import _installed_engine_commit, _versions


CONFIDENCES = (0.99, 0.95)
BASELINES = ("historical", "normal", "ewma_normal")


def _summarize(forecasts: list[Forecast], confidence: float) -> dict:
    flags = [forecast.exception for forecast in forecasts]
    tails = [forecast for forecast in forecasts if forecast.exception]
    coverage = kupiec_coverage(sum(flags), len(flags), confidence)
    return {
        "model": forecasts[0].model,
        "var_coverage": asdict(coverage),
        "expected_exceptions": len(flags) * (1 - confidence),
        "exception_independence": asdict(exception_independence(flags)),
        "mean_var_usd": float(np.mean([row.var for row in forecasts])),
        "mean_es_usd": float(np.mean([row.expected_shortfall for row in forecasts])),
        "es_severity": {
            "status": "descriptive_only" if tails else "no_var_exceptions",
            "tail_observations": len(tails),
            "mean_loss_minus_forecast_es_usd": float(np.mean([
                row.realized_loss - row.expected_shortfall for row in tails
            ])) if tails else None,
        },
    }


def analyze_volatility(
    losses: np.ndarray, fit_periods: int, validation_periods: int,
) -> tuple[dict, list[tuple[int, float, Forecast]]]:
    try:
        from .volatility import FAMILIES, fit_volatility, forecast_variances, risk_forecasts, score_validation
    except ModuleNotFoundError as exc:
        if exc.name == "arch":
            raise ValueError("Install the Lab with the volatility extra to run this experiment.") from exc
        raise

    losses = np.asarray(losses, dtype=float)
    if losses.ndim != 1 or not np.all(np.isfinite(losses)):
        raise ValueError("losses must be a finite one-dimensional sequence")
    if type(fit_periods) is not int or fit_periods < 100:
        raise ValueError("fit_periods must be an integer of at least 100")
    if type(validation_periods) is not int or not 2 <= validation_periods <= len(losses) - fit_periods - 2:
        raise ValueError("validation and final evaluation each need at least two observations")

    evaluation_start = fit_periods + validation_periods
    calibration = losses[:fit_periods]
    validation = losses[fit_periods:evaluation_start]
    candidates = [
        score_validation(fit_volatility(calibration, family, "garch"), validation)
        for family in FAMILIES
    ]
    selected = min(
        (fit for fit in candidates if fit.validation_nll_usd is not None),
        key=lambda fit: fit.validation_nll_usd, default=None,
    )
    window_lengths = (fit_periods, fit_periods // 2)
    comparison = {"validation_candidates": [asdict(candidate) for candidate in candidates]}
    comparison["selected_innovation"] = selected.family if selected else None
    comparison["fits"] = []

    prior_baseline = []
    records = []
    configurations = []
    for window in window_lengths:
        paths = []
        if selected is not None:
            garch = selected if window == fit_periods else fit_volatility(calibration[-window:], selected.family, "garch")
            iid = fit_volatility(calibration[-window:], selected.family, "iid")
            for fit in (garch, iid):
                if fit.status == "converged":
                    try:
                        variance = forecast_variances(fit, losses[fit_periods:])
                        forecasts_by_confidence = {
                            confidence: risk_forecasts(
                                fit, variance, losses, fit_periods, evaluation_start, confidence,
                            )
                            for confidence in CONFIDENCES
                        }
                        paths.append(forecasts_by_confidence)
                    except (ValueError, ArithmeticError) as exc:
                        fit = replace(fit, status="evaluation_failed", message=str(exc))
                comparison["fits"].append(asdict(fit))

        for confidence in CONFIDENCES:
            baseline = walk_forward(losses, window, confidence)
            if window == fit_periods and confidence == CONFIDENCES[0]:
                prior_baseline = [
                    _summarize([row for row in baseline if row.model == model], confidence) for model in BASELINES
                ]
            grouped = [
                [row for row in baseline if row.model == model and row.period >= evaluation_start]
                for model in BASELINES
            ]
            grouped.extend(path[confidence] for path in paths)
            configurations.append({
                "window": window, "confidence": confidence,
                "models": [_summarize(rows, confidence) for rows in grouped],
            })
            records.extend((window, confidence, row) for rows in grouped for row in rows)

    return {
        "fit_periods": fit_periods,
        "validation_periods": validation_periods,
        "evaluation_start": evaluation_start,
        "selection": comparison,
        "reference_baseline_from_calibration_end": prior_baseline,
        "sensitivity": configurations,
    }, records


def _p_value(value: float | None) -> str:
    return "—" if value is None else f"{value:.4g}"


def _report_lines(summary: dict) -> list[str]:
    timeline, selection = summary["timeline"], summary["selection"]
    lines = [
        "# QuantStress Lab — volatility and exception diagnostics", "",
        f"Calibration ends {timeline['calibration_end_utc']}. Validation ends {timeline['validation_end_utc']}.",
        f"Final evaluation closes from {timeline['first_evaluation_utc']} through {timeline['last_evaluation_utc']}.", "",
        "Models use positive USD losses. The split holds the final dates fixed across all sensitivity runs.", "",
        "## Model selection and convergence", "",
        f"Selected GARCH innovation **{selection['selected_innovation'] or 'unavailable'}** by lowest mean validation negative log density.",
        "Fits use zero mean, RMS-scaled losses, a unit GARCH variance backcast, and the arch starting-value routine. "
        "Coefficients are fixed after calibration. Each variance update uses a loss only after its forecast.", "",
        "| Model | Innovation | Calibration size | Fit status | Optimizer flag | Validation NLL |",
        "| --- | --- | ---: | --- | ---: | ---: |",
    ]
    attempts = selection["validation_candidates"] + [fit for fit in selection["fits"] if fit not in selection["validation_candidates"]]
    for fit in attempts:
        lines.append(
            f"| {fit['dependence']} | {fit['family']} | {fit['observations']} | {fit['status']} | "
            f"{fit['optimizer_flag'] if fit['optimizer_flag'] is not None else '—'} | "
            f"{_p_value(fit['validation_nll_usd'])} |"
        )
    failures = [fit for fit in attempts if fit["status"] != "converged"]
    for fit in failures:
        lines.extend(["", f"- {fit['dependence']} / {fit['family']} / {fit['observations']} observations. {fit['message']}"])

    lines.extend(["", "## Final evaluation and sensitivity", "",
                  "| Window | Confidence | Model | Forecasts | VaR hits (expected) | Kupiec p | Adjacent hits | Exact clustering p | Mean VaR | Mean ES | Mean loss − ES on hit days |",
                  "| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for case in summary["sensitivity"]:
        for model in case["models"]:
            coverage, independence = model["var_coverage"], model["exception_independence"]
            gap = model["es_severity"]["mean_loss_minus_forecast_es_usd"]
            lines.append(
                f"| {case['window']} | {case['confidence']:.0%} | {model['model']} | {coverage['observations']} | "
                f"{coverage['exceptions']} ({model['expected_exceptions']:.1f}) | {_p_value(coverage['asymptotic_p_value'])} | "
                f"{independence['n11']} | {_p_value(independence['exact_clustering_p_value'])} | "
                f"${model['mean_var_usd']:,.2f} | ${model['mean_es_usd']:,.2f} | "
                f"{'—' if gap is None else f'{gap:+,.2f} USD'} |"
            )
    lines.extend([
        "", "Kupiec measures VaR exception frequency. Christoffersen transition counts and the exact one-sided "
        "adjacent-hit test address first-order clustering. The asymptotic independence p-value is withheld "
        "for sparse or degenerate transition tables. The exact test assumes exchangeable placements under its null "
        "and is unavailable with fewer than two hits or when every forecast is a hit.", "",
        "The ES column on hit days is descriptive. It has no calibration p-value and depends on the VaR threshold. "
        "Coverage, clustering and ES severity answer different questions.", "",
        "The IID control shares the selected innovation family with GARCH and fits a constant conditional variance. "
        "The window comparison changes the rolling baseline windows and the length of the initial GARCH/IID fit. "
        "It uses the same calibration end and final evaluation dates.", "",
    ])
    return lines


def run_volatility_experiment(
    output: str | Path, *, source: str | Path, manifest: str | Path, exposures: dict[str, float],
    fit_periods: int = 500, validation_periods: int = 200,
) -> dict:
    target = Path(output)
    artifact_names = ("volatility-summary.json", "volatility-forecasts.csv", "volatility-report.md")
    inputs = {Path(source).resolve(), Path(manifest).resolve()}
    if any((target / name).resolve() in inputs for name in artifact_names):
        raise ValueError("input would be overwritten by a volatility report artifact")

    history = load_historical(source, manifest)
    summary, forecasts = analyze_volatility(history.losses_usd(exposures), fit_periods, validation_periods)
    dates = history.realized_at
    start = summary["evaluation_start"]
    summary.update({
        "schema_version": "1.0", "data_kind": "observed",
        "provenance": history.provenance, "signed_exposures_usd": exposures,
        "timeline": {
            "first_return_utc": utc_text(dates[0]),
            "calibration_end_utc": utc_text(dates[fit_periods - 1]),
            "first_validation_utc": utc_text(dates[fit_periods]),
            "validation_end_utc": utc_text(dates[start - 1]),
            "first_evaluation_utc": utc_text(dates[start]),
            "last_evaluation_utc": utc_text(dates[-1]),
        },
        "versions": {
            **_versions(), "quantrisk_commit": _installed_engine_commit(),
            **{name: version(name) for name in ("arch", "scipy", "pandas")},
        },
    })
    target.mkdir(parents=True, exist_ok=True)
    (target / artifact_names[0]).write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (target / artifact_names[1]).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "window", "confidence", *asdict(forecasts[0][2]), "forecast_origin_utc", "realization_utc",
        ])
        writer.writeheader()
        for window, confidence, forecast in forecasts:
            date = dates[forecast.period]
            writer.writerow({
                "window": window, "confidence": confidence, **asdict(forecast),
                "forecast_origin_utc": utc_text(date - DAY), "realization_utc": utc_text(date),
            })
    (target / artifact_names[2]).write_text("\n".join(_report_lines(summary)), encoding="utf-8")
    return summary
