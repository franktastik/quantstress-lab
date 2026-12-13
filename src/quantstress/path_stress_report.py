"""Reproduce the deterministic fixture and the synthetic path comparison."""

import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
from statistics import NormalDist, median

import numpy as np
from numpy.typing import NDArray
from quantrisk.margin import IsolatedPosition

from .path_stress import MarketStep, funding_breach_example, trace_position
from .report import _installed_engine_commit, _versions


POSITIONS = (
    IsolatedPosition("SYNTH_BTC", .2, 50_000, 2_000, .05),
    IsolatedPosition("SYNTH_ETH", 2, 2_500, 1_000, .05),
)
LOG_VOLATILITIES = (.02, .03)
INNOVATION_CORRELATION = ((1., .7), (.7, 1.))
FUNDING_RATE = .0005
SHOCK_RETURNS = (-.12, -.16)
SCENARIOS = ("baseline", "joint_gap")
Z_95 = NormalDist().inv_cdf(.975)


def wilson_interval(successes: int, observations: int) -> tuple[float, float]:
    """Two-sided 95% Wilson score interval for independent Bernoulli draws."""
    if type(successes) is not int or type(observations) is not int or not 0 <= successes <= observations or not observations:
        raise ValueError("Wilson interval requires integer counts with 0 <= successes <= observations")
    rate = successes / observations
    z2 = Z_95 ** 2
    denominator = 1 + z2 / observations
    center = (rate + z2 / (2 * observations)) / denominator
    half_width = Z_95 * math.sqrt((rate * (1 - rate) + z2 / (4 * observations)) / observations) / denominator
    return (
        0.0 if successes == 0 else max(0.0, center - half_width),
        1.0 if successes == observations else min(1.0, center + half_width),
    )


def simulated_marks(seed: int, paths: int, steps: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Generate paired positive synthetic marks, with and without a joint gap."""
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if type(paths) is not int or paths < 1:
        raise ValueError("paths must be a positive integer")
    if type(steps) is not int or steps < 2:
        raise ValueError("steps must be an integer of at least two")

    rng = np.random.Generator(np.random.PCG64(seed))
    innovations = rng.standard_normal((paths, steps, len(POSITIONS))) @ np.linalg.cholesky(INNOVATION_CORRELATION).T
    volatilities = np.asarray(LOG_VOLATILITIES)
    log_increments = innovations * volatilities - 0.5 * volatilities ** 2
    entries = np.asarray([position.entry_price for position in POSITIONS])
    with np.errstate(over="ignore", under="ignore"):
        baseline = entries * np.exp(np.cumsum(log_increments, axis=1))
    joint_gap = baseline.copy()
    joint_gap[:, steps // 2 - 1:, :] *= 1 + np.asarray(SHOCK_RETURNS)
    if not all(np.all(np.isfinite(marks)) and np.all(marks > 0) for marks in (baseline, joint_gap)):
        raise ValueError("simulated marks must remain finite and positive")
    return baseline, joint_gap


def _breaches(marks: NDArray[np.float64]) -> list[tuple[int | None, ...]]:
    outcomes = []
    for path in marks:
        breaches = []
        for asset, position in enumerate(POSITIONS):
            events = (
                MarketStep(mark, mark, FUNDING_RATE) for mark in path[:, asset].tolist()
            )
            breaches.append(trace_position(position, events).liquidation_step)
        outcomes.append(tuple(breaches))
    return outcomes


def _event_summary(steps: list[int | None]) -> dict:
    hits = [step for step in steps if step is not None]
    return {
        "breaches": len(hits), "fraction": len(hits) / len(steps),
        "wilson_95": wilson_interval(len(hits), len(steps)),
        "median_step_conditional_on_breach": median(hits) if hits else None,
    }


def _summarize_outcomes(outcomes: list[tuple[int | None, ...]]) -> dict:
    by_asset = {
        position.symbol: _event_summary([row[index] for row in outcomes])
        for index, position in enumerate(POSITIONS)
    }
    observed = [tuple(step for step in row if step is not None) for row in outcomes]
    return {
        **by_asset,
        "any": _event_summary([min(steps) if steps else None for steps in observed]),
        "both": _event_summary([max(steps) if len(steps) == len(POSITIONS) else None for steps in observed]),
    }


def _report_lines(summary: dict) -> list[str]:
    lines = [
        "# QuantStress Lab — hypothetical leveraged-path stress", "",
        f"Seed `{summary['seed']}`. {summary['paths']:,} paths per scenario, {summary['steps']} model steps per path.",
        "The opening positions are 5x longs with separate collateral and a synthetic 5% maintenance rate.", "",
        "The gap starts at step "
        f"{summary['joint_gap']['step']} and multiplies both marks by {1 + SHOCK_RETURNS[0]:.0%} and "
        f"{1 + SHOCK_RETURNS[1]:.0%}. Both scenarios reuse the same random draws.", "",
        "| Scenario | Event | Paths breached | Fraction of paths | 95% Wilson interval | Median step if breached |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for scenario, metrics in summary["scenarios"].items():
        for event, result in metrics.items():
            lower, upper = result["wilson_95"]
            hit_step = result["median_step_conditional_on_breach"]
            lines.append(
                f"| {scenario} | {event} | {result['breaches']:,} | {result['fraction']:.2%} | "
                f"{lower:.2%}–{upper:.2%} | {'—' if hit_step is None else hit_step} |"
            )
    lines.extend([
        "", "For both assets, the median step refers to the later breach. For either asset, it refers to the first.",
        "Intervals reflect Monte Carlo sampling under fixed assumptions. They do not measure market parameter "
        "uncertainty or the difference between the paired scenarios.", "",
        "The experiment uses simulated marks and explicit funding references that equal the simulated marks. "
        "The model checks maintenance at each visit after booking funding and stops the affected position "
        "at the first breach. There is no intrastep valuation, collateral sharing or forced-fill model.", "",
        "The scenarios have step numbers without calendar dates. Their shocks and intervals are hypothetical.", "",
    ])
    return lines


def run_path_stress(output: str | Path, *, seed: int = 42, paths: int = 2_000, steps: int = 20) -> dict:
    sample_marks = simulated_marks(seed, paths, steps)
    outcomes = {name: _breaches(marks) for name, marks in zip(SCENARIOS, sample_marks, strict=True)}
    example_position, example_steps = funding_breach_example()
    funded = trace_position(example_position, example_steps)
    unfunded = trace_position(
        example_position, (MarketStep(step.mark_price, step.funding_reference_price, 0) for step in example_steps),
    )
    summary = {
        "schema_version": "1.0", "data_kind": "synthetic_hypothetical",
        "seed": seed, "paths": paths, "steps": steps, "generator": "NumPy PCG64",
        "positions": [asdict(position) for position in POSITIONS],
        "log_volatilities_per_step": LOG_VOLATILITIES,
        "innovation_correlation": INNOVATION_CORRELATION,
        "funding_rate_per_step": FUNDING_RATE,
        "funding_reference": "synthetic proxy equal to the step mark",
        "joint_gap": {"step": steps // 2, "relative_shocks": SHOCK_RETURNS},
        "scenarios": {name: _summarize_outcomes(rows) for name, rows in outcomes.items()},
        "versions": {**_versions(), "quantrisk_commit": _installed_engine_commit()},
    }
    hand_calculated_case = {
        "data_kind": "synthetic_hand_calculated",
        "position": asdict(example_position),
        "steps": [asdict(step) for step in example_steps],
        "funded": {**asdict(funded), "liquidation_step": funded.liquidation_step},
        "no_funding_control": {**asdict(unfunded), "liquidation_step": unfunded.liquidation_step},
    }

    target = Path(output)
    target.mkdir(parents=True, exist_ok=True)
    for name, contents in [("path-summary.json", summary), ("hand-calculated-case.json", hand_calculated_case)]:
        (target / name).write_text(json.dumps(contents, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (target / "path-outcomes.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("scenario", "path", *(f"{position.symbol}_breach_step" for position in POSITIONS)))
        writer.writerows(
            (name, index, *row)
            for name, rows in outcomes.items()
            for index, row in enumerate(rows, start=1)
        )
    (target / "path-report.md").write_text("\n".join(_report_lines(summary)), encoding="utf-8")
    return summary
