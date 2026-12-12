# QS-002 — Bitcoin historical baseline

The run validated **1,461 daily BTC reference closes**, covering source dates **2021-01-01 through 2024-12-31**, with no gaps or duplicate dates in the selected window. It produced 1,460 simple returns and evaluated 960 one-day forecasts per model. The evaluation closes ran from **2022-05-18 through 2025-01-01 at 00:00 UTC**. The first 500 returns initialized training. The experiment fixed 99% confidence, EWMA decay at 0.94, and a $10,000 long USD-equivalent BTC exposure each day. [Coin Metrics PriceUSD definition](https://kb.talostrading.com/coinmetrics/network-data/network-data-overview/market/price#usd-denominated-closing-price)

| Model | VaR exceptions | Exception rate | Kupiec p-value | Mean VaR | Mean ES |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical simulation | 8 | 0.83% | 0.5931 | $825.95 | $1,046.34 |
| Fitted normal | 15 | 1.56% | 0.1056 | $683.07 | $783.50 |
| EWMA-normal | 15 | 1.56% | 0.1056 | $619.33 | $709.55 |

The target was 9.6 exceptions per model. None of the three results rejects unconditional coverage at the 5% level. Each empirical window has only five nominal tail observations. The test addresses VaR exception frequency, with ES calibration and exception clustering outside its scope. The backtest assumes reference prices are available at the UTC close and excludes execution, costs, and compounding.

All 25 offline tests passed. Replaying the historical input produced byte-identical JSON, CSV and Markdown files. The seed-42 comparison also reproduced its four pre-change output files.

[Model comparison screenshot](../../screenshots/qs-002/model-comparison.png) · [Dated historical forecast screenshot](../../screenshots/qs-002/historical-forecast.png)

![Model comparison showing VaR exceptions, Kupiec p-values, mean VaR, and mean ES for three baseline models](../../screenshots/qs-002/model-comparison.png)

## Reproduce from the Lab directory

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints.txt -e .
python -m unittest discover -s tests -v

mkdir -p results/qs-002/source
curl -fL 'https://raw.githubusercontent.com/coinmetrics/data/f1a36afb962731c387bb03982758ab0103063da5/csv/btc.csv' \
  -o results/qs-002/source/coinmetrics-btc.csv
python -m quantstress historical \
  --source results/qs-002/source/coinmetrics-btc.csv \
  --manifest examples/historical/coinmetrics-btc.json \
  --exposure BTC=10000 --window 500 --confidence 0.99 --decay 0.94 \
  --output results/qs-002/btc
python -m quantstress run --seed 42 --output results/qs-002/seed42
```

Retrieved 2026-12-12 at 19:33:59 UTC. The [manifest](coinmetrics-btc.json) records the source revision, exact SHA-256, license and transformations. The Lab shifts source dates to the following UTC midnight to represent interval close, calculates adjacent simple returns, and applies the fixed BTC exposure. Screenshots use the run's generated summary JSON and per-forecast CSV. Source data by Coin Metrics under CC BY-NC 4.0. [Source archive and license](https://github.com/coinmetrics/data/blob/f1a36afb962731c387bb03982758ab0103063da5/README.md#license) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
