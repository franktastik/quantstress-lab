"""Run with ``python -m quantstress run --seed 42 --output results/demo``."""

import argparse
import json

from .report import run_experiment, run_historical_experiment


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
    historical.add_argument("--source", required=True, help="Raw CSV with bytes matching the manifest hash")
    historical.add_argument("--manifest", required=True, help="Historical v1 provenance manifest (JSON)")
    historical.add_argument("--exposure", action="append", required=True, metavar="ASSET=USD")
    historical.add_argument("--window", type=int, default=500)
    historical.add_argument("--confidence", type=float, default=0.99)
    historical.add_argument("--decay", type=float, default=0.94)
    historical.add_argument("--output", default="results/historical")
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    try:
        if command == "historical":
            exposures = {}
            for entry in args.pop("exposure"):
                asset, separator, value = entry.partition("=")
                if not separator or not asset or asset in exposures:
                    raise ValueError(f"expected a distinct ASSET=USD exposure, got {entry!r}")
                exposures[asset] = float(value)
            summary = run_historical_experiment(**args, exposures=exposures)
        else:
            summary = run_experiment(**args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    result = {"data_kind": summary["data_kind"], "output": args["output"], "models": summary["models"]}
    if "coverage" in summary:
        result["coverage"] = summary["coverage"]
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
