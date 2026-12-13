# QuantStress Lab research report

The study asks whether a seeded baseline, a historical walk-forward backtest, and a volatility comparison give consistent evidence about tail risk. They give different answers. All three baselines exceeded their nominal 99% VaR exception count on the synthetic sample. The historical comparison produced sparse tails, and the GARCH model selected by validation log density produced fewer exceptions than expected in final evaluation. The leveraged-path experiment answers a separate question about maintenance breaches under hypothetical shocks.

![Four-panel figure showing 99% VaR exception rates in the synthetic, historical, and volatility runs, plus hypothetical path breach rates with Wilson intervals](research-summary.png)

The figure uses Coin Metrics Community BTC reference prices transformed into returns, losses, and forecasts for its two BTC panels. [Pinned data source](https://github.com/coinmetrics/data/blob/f1a36afb962731c387bb03982758ab0103063da5/README.md#license) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

## Data and methods

- **Synthetic baseline.** Seed 42 generated 1,500 scenarios using correlated Student-t innovations with capped simple returns. The long BTC and ETH and short SOL exposures stayed fixed in dollar terms. Historical and fitted normal estimates used the prior 500 losses. Zero-mean EWMA initialized from the same first window and updated after each forecast. This run uses synthetic observation numbers with no market dates. [Generated baseline summary](../seed42/summary.json)
- **Historical BTC.** The pinned archive covers source dates January 1, 2021 through December 31, 2024. The importer verified the file's SHA-256 and 1,461 consecutive closes. It mapped each source date to the following UTC midnight and computed 1,460 close-to-close simple returns. A fixed $10,000 long USD-equivalent exposure turned each return into a loss. The first 500 returns initialized training. [Source manifest](../historical/coinmetrics-btc.json) · [Coin Metrics PriceUSD definition](https://kb.talostrading.com/coinmetrics/network-data/network-data-overview/market/price#usd-denominated-closing-price)
- **Volatility.** The losses from the first 500 BTC returns calibrated Gaussian and Student-t GARCH(1,1). The next 200 selected the innovation distribution by mean negative log density. Coefficients stayed fixed for the final 760 forecasts. New losses updated variance only after their forecasts. The comparison used the same final dates for the three baselines, GARCH, and a constant-variance control with the selected innovation family. [Fitting and sensitivity results](../volatility/RESULTS.md)
- **Leveraged paths.** The model applies funding before testing maintenance at each discrete mark, with separately collateralized 5× longs. A hand calculation established the first-breach behavior. Seed 42 generated 2,000 paired paths per scenario with 20 discrete steps, a 0.70 innovation correlation, and either the baseline or a joint gap at step 10. [Assumptions and case calculation](../path_stress/RESULTS.md)

Loss is negative P&L. VaR is the model's upper loss quantile, and Expected Shortfall (ES) estimates the mean loss in the tail. Historical simulation uses QuantRisk Engine's inverse empirical quantile and fractional-tail ES. The fitted normal model uses the rolling sample mean and standard deviation. EWMA-normal updates variance recursively and assumes zero mean. [Pinned QuantRisk estimators](https://github.com/franktastik/QuantRisk-Engine/blob/4b1fbc3fc93c0e856a1e8b3503ffec1d0f155ca5/src/quantrisk/risk.py)

## Results

| 99% VaR comparison | Forecasts per model | Expected exceptions | Historical | Fitted normal | EWMA-normal | Student-t GARCH | Student-t constant variance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Seed-42 synthetic baseline | 1,000 | 10.0 | 19 | 23 | 19 | — | — |
| Historical BTC baseline | 960 | 9.6 | 8 | 15 | 15 | — | — |
| BTC volatility comparison | 760 | 7.6 | 5 | 9 | 10 | 1 | 0 |

The 960 historical evaluations closed from May 18, 2022 through January 1, 2025 UTC. The final 760 volatility evaluations closed from December 4, 2022 through January 1, 2025 UTC. All five models in the volatility comparison share those 760 dates.

Student-t GARCH scored 7.151 on validation versus 7.264 for Gaussian GARCH, where lower is better. On final evaluation, its 99% VaR exception count was 1 against 7.6 expected. Its Kupiec p-value was 0.00242. At 95%, the model recorded 19 exceptions against 38 expected. A 250-return calibration produced zero 99% exceptions and estimated zero weight on the previous squared loss. The selected model's predictive density score and final VaR coverage therefore tell different stories. [Kupiec on unconditional coverage](https://fraser.stlouisfed.org/files/docs/publications/bog_feds/feds_1995-024.pdf)

| Hypothetical path event | Baseline | Joint gap |
| --- | ---: | ---: |
| At least one position breaches | 420/2,000 (21.00%) | 1,609/2,000 (80.45%) |
| Both positions breach | 87/2,000 (4.35%) | 1,018/2,000 (50.90%) |

The 95% Wilson intervals for at least one breach were 19.27–22.84% and 78.65–82.13%, respectively. They quantify Monte Carlo sampling variation within each scenario under fixed assumptions. The worked position first breached at step 2 after funding left $40 of equity against $43 of maintenance. The same mark left $60 of equity when funding was zero. [Wilson interval reference](https://nvlpubs.nist.gov/nistpubs/TechnicalNotes/NIST.TN.2119.pdf#page=15)

## Where the diagnostics are weak

- **Coverage and clustering.** At 99%, a 500-return window has only five nominal empirical tail observations. The original 960-forecast BTC series had just one consecutive exception pair per model. The exact adjacent-hit p-values were 0.0571 for historical simulation and 0.1991 for both normal models. The final GARCH and constant-variance models had too few 99% hits even for that exact test. An exploratory 95% fitted-normal p-value of 0.0496 came from overlapping sensitivity checks. Treat it as exploratory evidence. [Christoffersen on exception independence](https://users.ssc.wisc.edu/~behansen/718/Christoffersen1998.pdf#page=5)
- **Expected Shortfall.** The final 99% GARCH mean ES was $1,117.57. On its single VaR hit, the loss was $212.05 below the corresponding ES forecast. The report's hit-day severity check is descriptive. Formal ES calibration remains untested. [Volatility severity results](../volatility/RESULTS.md#final-evaluation)
- **Historical scope.** Both BTC experiments use the same archive vintage and overlapping dates. The source snapshot gives no publication-latency guarantee, so close-time availability is an assumption. The analysis uses daily reference closes. Execution and trading costs remain outside its scope.
- **Path scope.** The gaps, funding, asset dependence, and maintenance rate are specified for the simulation. The model checks discrete marks with constant-rate isolated margin. Exchange tiers, forced fills, and intrastep moves remain outside it. The simulated breach fractions apply to that setup.

## Reproduce the report

From the Lab checkout with Python 3.12 and Git, install the package, download the pinned archive, and run all four experiments. The historical commands verify the raw CSV against the manifest. The test suite and experiments run offline after setup.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints.txt -e '.[volatility]' 'matplotlib==3.11.2'
python -m unittest discover -s tests -v

qs_report_dir=results/qs-005
mkdir -p "$qs_report_dir/source"
curl -fL 'https://raw.githubusercontent.com/coinmetrics/data/f1a36afb962731c387bb03982758ab0103063da5/csv/btc.csv' \
  -o "$qs_report_dir/source/coinmetrics-btc.csv"
python -m quantstress run --seed 42 --periods 1500 --window 500 --confidence 0.99 \
  --decay 0.94 --df 5 --output "$qs_report_dir/synthetic"
python -m quantstress historical --source "$qs_report_dir/source/coinmetrics-btc.csv" \
  --manifest examples/historical/coinmetrics-btc.json --exposure BTC=10000 \
  --window 500 --confidence 0.99 --decay 0.94 --output "$qs_report_dir/historical"
python -m quantstress volatility --source "$qs_report_dir/source/coinmetrics-btc.csv" \
  --manifest examples/historical/coinmetrics-btc.json --exposure BTC=10000 \
  --fit-periods 500 --validation-periods 200 --output "$qs_report_dir/volatility"
python -m quantstress path-stress --seed 42 --paths 2000 --steps 20 --output "$qs_report_dir/path-stress"
python examples/research/render.py --results-dir "$qs_report_dir" --output "$qs_report_dir/research-summary.png"
```

Verification used Python 3.12.16, NumPy 2.3.5, arch 8.0.0, SciPy 1.18.1, pandas 3.1.2, and the pinned QuantRisk Engine commit. All 40 tests passed. Each rerun matched its corresponding saved outputs byte for byte in this environment. [Figure renderer](render.py)

## CV bullets

- Built a Python walk-forward risk lab with an auditable BTC data import, validating 1,461 daily reference closes and comparing three VaR and Expected Shortfall baselines over 960 forecasts per model. [Historical backtest evidence](../historical/RESULTS.md)
- Compared Gaussian and Student-t GARCH using chronological calibration and validation, evaluated five models on 760 common BTC forecast dates, and reported coverage, adjacent-hit diagnostics, and ES severity. [Volatility evidence](../volatility/RESULTS.md)
- Implemented funding and first-breach checks for isolated leveraged positions, verified the calculations against a hand-worked case, and evaluated 2,000 paths per scenario with Wilson intervals. [Path stress evidence](../path_stress/RESULTS.md)
