"""Draw the QS-005 summary from the four experiment output directories."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


INK = "#122335"
MUTED = "#485d70"
TEAL = "#087675"
BLUE = "#30458e"
SLATE = "#728397"
RUST = "#a84324"
GRID = "#dbe5e9"
MODEL_LABELS = {
    "historical": "Historical", "normal": "Fitted normal", "ewma_normal": "EWMA-normal",
}


def _read(directory: Path, relative_file: str) -> dict:
    return json.loads((directory / relative_file).read_text(encoding="utf-8"))


def _panel(axis, title: str, subtitle: str) -> None:
    axis.text(0, 1.21, title, transform=axis.transAxes, weight="bold", size=14, color=INK)
    axis.text(0, 1.09, subtitle, transform=axis.transAxes, size=9.5, color=MUTED)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(axis="both", length=0, colors=INK)
    axis.xaxis.grid(True, color=GRID)
    axis.set_axisbelow(True)


def _coverage_panel(axis, title: str, models: dict, confidence: float, labels: dict[str, str]) -> None:
    entries = [(name, coverage["exceptions"], coverage["observations"]) for name, coverage in models.items()]
    forecasts = entries[0][2]
    _panel(axis, title, f"{forecasts:,} forecasts per model at {confidence:.0%} VaR")
    for row, (model, hits, count) in enumerate(entries):
        axis.barh(row, hits / count, height=.56, color=BLUE if model == "garch" else TEAL)
        axis.text(.98, row, f"{hits}/{count:,}", transform=axis.get_yaxis_transform(),
                  ha="right", va="center", color=INK, size=10)
    axis.set(yticks=range(len(entries)), yticklabels=[labels[model] for model, _, _ in entries],
             xlim=(0, .031), ylim=(len(entries) - .56, -.45))
    axis.set_xticks([0, .01, .02, .03])
    axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.axvline(1 - confidence, color=RUST, lw=1.5, linestyle="--")
    axis.set_xlabel("VaR exception rate", color=MUTED, labelpad=5)


def _stress_panel(axis, stress: dict) -> None:
    _panel(axis, "Leveraged-path stress", f"{stress['paths']:,} hypothetical paths per scenario")
    entries = [
        ("Baseline · at least one", "baseline", "any"), ("Joint gap · at least one", "joint_gap", "any"),
        ("Baseline · both", "baseline", "both"), ("Joint gap · both", "joint_gap", "both"),
    ]
    for index, (_, scenario, event) in enumerate(entries):
        result = stress["scenarios"][scenario][event]
        rate = result["fraction"]
        lower, upper = result["wilson_95"]
        axis.barh(index, rate, height=.57, color=TEAL if scenario == "joint_gap" else SLATE)
        axis.errorbar(rate, index, xerr=[[rate - lower], [upper - rate]],
                      fmt="none", ecolor=INK, capsize=3)
        axis.text(.98, index, f"{rate:.2%}", transform=axis.get_yaxis_transform(),
                  ha="right", va="center", color=INK, size=10)
    axis.set(yticks=range(len(entries)), yticklabels=[label for label, _, _ in entries],
             xlim=(0, 1), ylim=(len(entries) - .56, -.45))
    axis.set_xticks([0, .25, .50, .75, 1.])
    axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.set_xlabel("Paths with a maintenance breach", color=MUTED, labelpad=5)


def render(results_dir: Path, output: Path) -> None:
    synthetic = _read(results_dir, "synthetic/summary.json")
    historical = _read(results_dir, "historical/summary.json")
    volatility = _read(results_dir, "volatility/volatility-summary.json")
    stress = _read(results_dir, "path-stress/path-summary.json")
    base_volatility = next(
        case for case in volatility["sensitivity"]
        if case["window"] == volatility["fit_periods"] and case["confidence"] == .99
    )
    innovation_label = {"student_t": "Student-t", "normal": "Gaussian"}.get(
        volatility["selection"]["selected_innovation"], ""
    )
    volatility_labels = {**MODEL_LABELS, "garch": f"{innovation_label} GARCH", "iid": f"{innovation_label} IID"}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    figure = plt.figure(figsize=(14, 8.6), facecolor="white")
    cells = figure.add_gridspec(2, 2, left=.15, right=.955, bottom=.155, top=.775,
                               hspace=.9, wspace=.66)
    figure.text(.052, .93, "QuantStress Lab research results", weight="bold", size=25, color=INK)
    figure.text(.052, .875, "VaR exception rates and hypothetical maintenance breaches",
                size=13, color=MUTED)
    _coverage_panel(figure.add_subplot(cells[0, 0]), "Synthetic baseline",
                    {m["model"]: m for m in synthetic["models"]}, synthetic["confidence"], MODEL_LABELS)
    _coverage_panel(figure.add_subplot(cells[0, 1]), "Historical BTC baseline",
                    {m["model"]: m for m in historical["models"]}, historical["confidence"], MODEL_LABELS)
    _coverage_panel(figure.add_subplot(cells[1, 0]), "BTC volatility comparison",
                    {m["model"]: m["var_coverage"] for m in base_volatility["models"]},
                    base_volatility["confidence"], volatility_labels)
    _stress_panel(figure.add_subplot(cells[1, 1]), stress)
    figure.text(.052, .072,
                "Dashed line is the nominal VaR exception rate. Stress whiskers are 95% Wilson intervals.",
                size=9.5, color=MUTED)
    figure.text(.052, .040,
                "BTC reference closes by Coin Metrics (CC BY-NC 4.0), transformed into losses and forecasts.",
                size=9.5, color=MUTED)

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    render(options.results_dir, options.output)
