"""Run with ``python -m quantstress run --seed 42 --output results/demo``."""

import argparse
import json

from .path_stress_report import run_path_stress
from .report import run_experiment, run_historical_experiment
from .volatility_report import run_volatility_experiment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reproducible synthetic and historical risk-model experiments")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="Generate scenarios and write a walk-forward comparison")
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--periods", type=int, default=1500)
    run.add_argument("--window", type=int, default=500)
    run.add_argument("--confidence", type=float, default=0.99)
    run.add_argument("--decay", type=float, default=0.94)
    run.add_argument("--df", type=float, default=5.0, dest="degrees_of_freedom")
    run.add_argument("--output", default="results/demo")
    historical = subparsers.add_parser("historical", help="Validate a local dataset and run the same baseline")
    volatility = subparsers.add_parser("volatility", help="Compare volatility models and exception diagnostics")
    for experiment in (historical, volatility):
        experiment.add_argument("--source", required=True, help="Raw CSV with bytes matching the manifest hash")
        experiment.add_argument("--manifest", required=True, help="Historical v1 provenance manifest (JSON)")
        experiment.add_argument("--exposure", action="append", required=True, metavar="ASSET=USD")
    historical.add_argument("--window", type=int, default=500)
    historical.add_argument("--confidence", type=float, default=0.99)
    historical.add_argument("--decay", type=float, default=0.94)
    historical.add_argument("--output", default="results/historical")
    volatility.add_argument("--fit-periods", type=int, default=500)
    volatility.add_argument("--validation-periods", type=int, default=200)
    volatility.add_argument("--output", default="results/volatility")
    stress = subparsers.add_parser("path-stress", help="Run hypothetical leveraged paths and the funding fixture")
    stress.add_argument("--seed", type=int, default=42)
    stress.add_argument("--paths", type=int, default=2_000)
    stress.add_argument("--steps", type=int, default=20)
    stress.add_argument("--output", default="results/path-stress")
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    try:
        if command in ("historical", "volatility"):
            exposures = {}
            for entry in args.pop("exposure"):
                asset, separator, value = entry.partition("=")
                if not separator or not asset or asset in exposures:
                    raise ValueError(f"expected a distinct ASSET=USD exposure, got {entry!r}")
                exposures[asset] = float(value)
            experiment = run_historical_experiment if command == "historical" else run_volatility_experiment
            summary = experiment(**args, exposures=exposures)
        elif command == "path-stress":
            summary = run_path_stress(**args)
        else:
            summary = run_experiment(**args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    result = {"data_kind": summary["data_kind"], "output": args["output"]}
    if command == "path-stress":
        result.update(paths=summary["paths"], steps=summary["steps"], scenarios=summary["scenarios"])
    elif command == "volatility":
        result.update(
            timeline=summary["timeline"],
            selected_innovation=summary["selection"]["selected_innovation"],
            final_comparison=summary["sensitivity"][0],
        )
    else:
        result["models"] = summary["models"]
        if "coverage" in summary:
            result["coverage"] = summary["coverage"]
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
