# QS-004 — Leveraged-path stress

The hand-calculated case uses a 1-unit long entered at $1,000, $200 of isolated collateral, and 5% maintenance on marked notional. Funding accrues before the maintenance check at each step. The funding reference stays at $1,000, so a 1% positive rate charges $10 per step. [QuantRisk Engine isolated margin model](https://github.com/franktastik/QuantRisk-Engine/blob/4b1fbc3fc93c0e856a1e8b3503ffec1d0f155ca5/src/quantrisk/margin.py)

| Step | Mark | Cumulative funding paid | Equity | Maintenance | Breach |
| ---: | ---: | ---: | ---: | ---: | --- |
| 0 | $1,000 | $0 | $200 | $50.00 | No |
| 1 | $950 | $10 | $140 | $47.50 | No |
| 2 | $860 | $20 | $40 | $43.00 | Yes |

At step 2 the analytical threshold is $863.16. With funding set to zero, equity at the same mark is $60 and the path reaches the recovery mark. The funded position stops at its first breach.

## Correlated paths

Seed 42 generated 2,000 independent paths per scenario, each with 20 discrete steps. The positions are illustrative 5x longs with separate collateral. They hold 0.2 BTC-equivalent units entered at $50,000 against $2,000 of collateral and 2 ETH-equivalent units entered at $2,500 against $1,000. Both maintenance rates are fixed at 5%.

The simulation uses Gaussian log-return innovations with 0.70 correlation and 2% and 3% per-step volatility. It subtracts half the squared volatility in log units to center each baseline simple return at zero in expectation. Both scenarios reuse the same random draws. The joint gap multiplies BTC and ETH marks by 0.88 and 0.84 from step 10 onward. Funding is 0.05% per step using a reference price set equal to the simulated mark. The cash transfer uses signed quantity.

| Scenario | BTC breach | ETH breach | At least one breach (95% interval) | Both breach (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 5.30% | 20.05% | 21.00% (19.27–22.84%) | 4.35% (3.54–5.33%) |
| Joint gap | 55.70% | 75.65% | 80.45% (78.65–82.13%) | 50.90% (48.71–53.09%) |

These are hypothetical scenarios with no calendar dates. Wilson intervals measure Monte Carlo sampling variation under the fixed model. The replay approximates first observed maintenance breaches at the modeled steps and excludes exchange margin tiers, intrastep moves, collateral transfers, forced fills and liquidation fees. [Wilson score interval reference](https://nvlpubs.nist.gov/nistpubs/TechnicalNotes/NIST.TN.2119.pdf#page=15)

## Reproduce

From the Lab directory after installation:

```bash
python -m quantstress path-stress --seed 42 --paths 2000 --steps 20 --output results/qs-004/base
python -m unittest discover -s tests -p test_path_stress.py -v
```

The command writes the full case and unfunded control in `hand-calculated-case.json`, rates and intervals in `path-summary.json`, first breach steps in `path-outcomes.csv`, and the comparison in `path-report.md`.
