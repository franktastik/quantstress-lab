# QuantStress Lab

Reproducible experiments in portfolio tail risk and model validation. The first experiment compares historical simulation, a fitted normal model, and a zero-mean EWMA-normal model using strictly chronological one-observation forecasts.

[Research report, combined figure, reproduction commands, and CV bullets](examples/research/RESULTS.md)

## Historical BTC results

The walk-forward baseline evaluated 960 one-day forecasts per model using four years of Coin Metrics BTC reference prices.

![Bitcoin backtest comparison showing VaR exceptions, Kupiec p-values, mean VaR, and mean Expected Shortfall for three models](screenshots/qs-002/model-comparison.png)

![Historical simulation chart showing daily Bitcoin losses, VaR and Expected Shortfall forecasts, and VaR exceptions over time](screenshots/qs-002/historical-forecast.png)

- [RESULTS.md and reproduction commands](examples/historical/RESULTS.md)
- [Model comparison screenshot](screenshots/qs-002/model-comparison.png)
- [Historical forecast screenshot](screenshots/qs-002/historical-forecast.png)

## Volatility and exception diagnostics

Student-t GARCH was selected on pre-evaluation data. It recorded one 99% VaR exception over 760 final forecasts, against 7.6 expected. [QS-003 results and reproduction commands](examples/volatility/RESULTS.md)

![BTC diagnostic comparison showing VaR exceptions at 99% and 95%, exact clustering p-values, and mean VaR and Expected Shortfall](screenshots/qs-003/volatility-diagnostics.png)

## Leveraged-path stress

The example tracks funding and isolated maintenance along a hand-calculated position and two paired, hypothetical price scenarios. [QS-004 results and reproduction commands](examples/path_stress/RESULTS.md)

## Run locally

Requires Python 3.12 or newer and Git. The Lab calls the shared VaR and Expected Shortfall estimators from [QuantRisk Engine](https://github.com/franktastik/QuantRisk-Engine). The installation below resolves the published Engine commit pinned in `pyproject.toml`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints.txt -e .
python -m unittest discover -s tests -v
python -m quantstress run --seed 42 --output results/demo
```

After installation, the tests, synthetic demo and historical replay run offline. The historical replay needs a local copy of the input CSV and its manifest. For simultaneous development of both projects, install NumPy with `pip install -c constraints.txt numpy`, install a local Engine checkout with `pip install -e PATH_TO_ENGINE`, and install the Lab with `pip install --no-deps -e .`.

## Research question

How do three baseline tail-risk models behave under a controlled heavy-tailed synthetic scenario process, when each forecast uses only observations already available?

The demonstration uses fixed signed USD exposures. Its arithmetic return shocks come from a correlated Student-t construction with explicitly bounded extremes. It is a synthetic experiment, not a reconstruction of cryptocurrency history or a buy-and-hold trading strategy.

## Outputs

The run writes machine-readable results, per-forecast CSV data, aligned returns, and a Markdown report. Synthetic reports include seed and generator settings. Historical reports include provenance, UTC origins and realization times, and the initial training and evaluation dates.

The [first notebook](experiments/01_walk_forward_risk.ipynb) introduces the experiment and calls the same tested package. Install Jupyter separately if you want to open it as a notebook; the CLI is the minimal reproducible path.

## Interpreting the diagnostic

A VaR exception means realized loss is strictly greater than that observation's forecast VaR. Kupiec's diagnostic compares the exception frequency with the model's target frequency. A large p-value does not prove a model is correct. The diagnostic does not test exception clustering or validate Expected Shortfall, and small expected exception counts limit its usefulness.

## Historical input

The [historical results](examples/historical/RESULTS.md#reproduce-from-the-lab-directory) show how to replay the pinned Coin Metrics dataset. For other sources, use `input_format: historical_csv` with the header `timestamp_utc,asset,currency,interval,value_kind,value`. Include one row per asset at every UTC midnight, with assets listed in manifest order. Use USD, a daily interval (`1d`), and either positive prices or decimal simple returns of at least −1. A return belongs to the UTC close of its 24-hour interval.

The [manifest template](examples/historical/coinmetrics-btc.json) records the source, license, retrieval time, inclusive coverage, and SHA-256 of the raw CSV. The importer rejects incomplete coverage and uses adjacent closes to compute simple returns from prices.
