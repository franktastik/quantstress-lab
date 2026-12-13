# QS-003 — BTC volatility and exception diagnostics

On the pinned Coin Metrics BTC dataset, 500 daily returns calibrated the models, the next 200 selected the GARCH innovation distribution, and the final **760** evaluated it. The final UTC closes ran from **2022-12-04 through 2025-01-01**. The study held a $10,000 long BTC exposure fixed. It reused dates already studied in QS-002, so this is a retrospective chronological evaluation. [Data manifest](../historical/coinmetrics-btc.json)

![Volatility comparison showing observed VaR exceptions at 99% and 95%, exact clustering p-values, and average VaR and ES](../../screenshots/qs-003/volatility-diagnostics.png)

## Final evaluation

| Model, 500-day configuration | 99% VaR exceptions | 95% VaR exceptions | 99% mean VaR | 99% mean ES |
| --- | ---: | ---: | ---: | ---: |
| Historical simulation | 5 | 34 | $772.61 | $1,002.72 |
| Fitted normal | 9 | 26 | $635.23 | $729.23 |
| EWMA-normal | 10 | 34 | $573.81 | $657.39 |
| Student-t GARCH(1,1) | 1 | 19 | $841.84 | $1,117.57 |
| Student-t constant volatility | 0 | 4 | $1,083.22 | $1,483.35 |

- **VaR frequency.** Expected counts were 7.6 at 99% and 38 at 95%. The 500-day GARCH had fewer hits at both thresholds. Its 99% Kupiec p-value was 0.00242. With a 250-day calibration, GARCH hit counts changed to 0 at 99% and 11 at 95%. The 250-day fit estimated zero weight on the last squared loss, so its variance barely differed from the constant-volatility control in evaluation.
- **Exception clustering.** On the original 960-forecast QS-002 evaluation, all three baselines had one consecutive hit pair. The exact one-sided p-values were 0.0571 for historical simulation and 0.1991 for both normal models. In the 760-day evaluation all five models had zero adjacent 99% hit pairs. GARCH and the constant-volatility model had too few 99% hits to test for clustering. The 500-day fitted normal had a 95% exact p-value of 0.0496 in an exploratory sensitivity check with multiple comparisons. [Christoffersen’s transition likelihood](https://users.ssc.wisc.edu/~behansen/718/Christoffersen1998.pdf#page=5)
- **Expected Shortfall.** The 500-day GARCH’s single 99% VaR hit had a realized loss $212.05 below its ES forecast. The generated report lists these severity gaps and sample sizes separately. ES calibration remains untested. [ES backtesting reference](https://www.msci.com/downloads/web/msci-com/research-and-insights/paper/backtesting-risk-models-august-2016/MSCI_Backtesting_August2016.pdf)

## Fitting and selection

The zero-mean GARCH(1,1) fit uses losses divided by calibration RMS, an initial variance backcast of 1 in those units, and the optimizer’s built-in starting values. After calibration, coefficients are fixed and variance updates use the preceding realized loss. Gaussian and standardized Student-t candidates were compared by mean validation negative log density in USD. Student-t scored **7.151** versus **7.264** for Gaussian. All five distinct fits converged with optimizer flag 0. The output records status, parameters, and failure messages and omits failed fits from the comparison. The constant-volatility control uses the selected Student-t family and estimates its own variance and degrees of freedom. [arch 8.0.0 model source](https://github.com/bashtage/arch/blob/v8.0.0/arch/univariate/volatility.py) · [Innovation distributions](https://github.com/bashtage/arch/blob/v8.0.0/arch/univariate/distribution.py)

## Reproduce

Download and verify the same input described in [QS-002](../historical/RESULTS.md#reproduce-from-the-lab-directory). Then run from the Lab directory:

```bash
python -m pip install -c constraints.txt -e '.[volatility]'
python -m unittest discover -s tests -v
python -m quantstress volatility \
  --source results/qs-002/source/coinmetrics-btc.csv \
  --manifest examples/historical/coinmetrics-btc.json \
  --exposure BTC=10000 --fit-periods 500 --validation-periods 200 \
  --output results/qs-003/btc
```

The command writes fit diagnostics and transition counts in `volatility-summary.json`, dated forecasts in `volatility-forecasts.csv`, and all 250-/500-day comparisons in `volatility-report.md`. The screenshot comes from the generated summary. Source prices by Coin Metrics under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
