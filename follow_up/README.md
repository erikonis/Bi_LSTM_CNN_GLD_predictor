# Follow-up: does the network predict the next day?

December 2026. The project was submitted and graded in January 2026 (tag `submitted`). This folder was added
afterwards and is not a part of the graded work.

The report describes one training of the network and does not compare it with other forecasts. This follow-up
adds both, on the same data, the same 30-day windows, the same five folds and the same test years.

## Result

The network does not predict the closing price of the next day better than the assumption that the price stays
the same. This holds for every test year.

Mean absolute error of the predicted change, in percentage points (lower is better):

| Forecast | 2021 | 2022 | 2023 | 2024 | 2025 | All days | Correct direction |
|---|---|---|---|---|---|---|---|
| Unchanged price | 0.628 | 0.741 | 0.629 | 0.736 | 0.952 | 0.7330 | |
| Mean of the past | 0.629 | 0.741 | 0.629 | 0.732 | 0.945 | 0.7312 | 53.5% |
| Same change as today | 0.923 | 1.090 | 0.909 | 1.063 | 1.396 | 1.0698 | 47.7% |
| Ridge regression, last day | 0.629 | 0.741 | 0.629 | 0.733 | 0.947 | 0.7316 | 53.3% |
| Ridge regression, 30 days | 0.629 | 0.741 | 0.630 | 0.742 | 0.947 | 0.7335 | 51.7% |
| Gradient boosting, last day | 0.635 | 0.741 | 0.629 | 0.732 | 0.959 | 0.7350 | 50.8% |
| Network, values of the report | 0.649 | 0.813 | 0.695 | 0.874 | 1.107 | | |
| Network as submitted, 20 seeds | 0.637 | 0.762 | 0.675 | 0.825 | 1.054 | 0.7854 ± 0.0123 | 51.6% |
| Network corrected, 20 seeds | 0.634 | 0.740 | 0.627 | 0.736 | 0.944 | 0.7323 ± 0.0020 | 53.2% |

- As submitted, the network is worse than the unchanged price in all 20 trainings (Diebold-Mariano test, p < 0.05
  in each).
- After the correction it is neither better nor worse, again in all 20 trainings.
- The price rose on 53.5% of the test days. A forecast that always says "up" is therefore correct as often as the
  best model.

## What was corrected

1. Early stopping was meant to restore the weights of the best epoch. `state_dict().copy()` is a shallow copy, so
   the stored weights changed with the further training, and the network of the last epoch was tested.
   `train_model.py` now makes a deep copy.
2. The same network was carried from fold to fold. In the corrected procedure, each fold starts with a new one.
   This is done in `repeated_runs.py` only.
3. The default target of `train_interface.py` was `Log_Ret_Close`, the change of the current day, which is also an
   input. It is now `Target_Close_Norm`, the change of the next day.

The third point concerns the model that is included in `data/models/GLD`. Its metadata name the target
`Log_Ret_Close`, which explains its directional accuracy of 99.1%: it repeats the change of today and does not
forecast tomorrow. The file was left as it was submitted. The values in the report come from other trainings, with
the correct target.

The forecast in the window of the application had errors of its own. They do not affect the results here or in the
report, which use the stored dataset.

1. The entered day was removed from the window, because it has no target yet. The network always saw the last stored
   days, and every input gave the same output.
2. The high was used as the close, the low as the high, and the close as the low.
3. The window had 12 days instead of 30, because the indicators need more history than was loaded.
4. The news were lost: Yahoo had changed the format of its entries, and every article was dropped without a message.

The application now prepares an entered day exactly as in the training, which `tests/test_forecast.py` checks.

## Which inputs help

Corrected procedure, 10 seeds each (20 for all inputs):

| Inputs | Error, all days | Correct direction |
|---|---|---|
| Prices and volume | 0.7316 ± 0.0013 | 52.4% |
| Prices, volume and indicators | 0.7325 ± 0.0019 | 53.0% |
| Prices, volume and news | 0.7317 ± 0.0022 | 53.4% |
| All | 0.7323 ± 0.0020 | 53.2% |

The differences between the groups are smaller than the spread between random seeds. Indicators and news
sentiment do not reduce the error measurably.

The length of the window, with all inputs:

| Window | Error, all days | Correct direction | Seeds |
|---|---|---|---|
| 10 days | 0.7305 ± 0.0007 | 53.3% | 10 |
| 20 days | 0.7334 ± 0.0018 | 52.4% | 10 |
| 30 days, as in the report | 0.7323 ± 0.0020 | 53.2% | 20 |

A shorter window does not lead to a useful forecast either. With 10 days, one of ten trainings is significantly
better than the unchanged price. With this number of tests, one such result can occur by chance.

## Simulated trading

Yearly Sharpe ratio of the strategy of the report. Mean and standard deviation of 20 seeds, and the lowest and
highest value:

| | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|
| Report | 1.55 | 0.58 | -0.65 | -0.85 | -0.96 |
| As submitted | -0.17 ± 1.02 | 1.02 ± 0.54 | 0.32 ± 0.73 | -0.38 ± 0.90 | -0.61 ± 0.82 |
| Lowest and highest | -2.37, 1.54 | -0.02, 2.31 | -1.28, 1.83 | -1.96, 1.09 | -2.12, 0.93 |
| Corrected | -0.62 ± 0.22 | 0.30 ± 0.36 | 0.51 ± 0.93 | 0.94 ± 0.83 | 2.05 ± 0.92 |
| Always up | -0.54 | 0.13 | 0.82 | 1.82 | 2.71 |

The profit of a year depends more on the random seed than on the skill of the model. The corrected network has
good values in 2024 and 2025 because it mostly predicts a rising price, in years in which the price rose.

## Market phases

Error of the network relative to the unchanged price. The test days are divided by the volatility and by the
direction of the 30 days before them, which are known when the forecast is made.

| | Calm | Volatile | Rising | Falling |
|---|---|---|---|---|
| As submitted | 1.063 | 1.079 | 1.078 | 1.059 |
| Corrected | 0.997 | 1.000 | 0.998 | 1.002 |

The report assumes that the network works in volatile phases and fails in steady growth. The follow-up does not
support this: the disadvantage is about the same in all phases.

## Limits

- One fund and one interval (a day). The result does not apply to other markets or intervals.
- The architecture and its settings were not searched again. They are those of the report.
- The strategy is calculated from closing prices, and assumes that a trade at this price is possible.

## Run it

Needs Python with `numpy`, `pandas`, `pyarrow`, `scikit-learn`, `scipy` and `torch`. A processor is sufficient.

```bash
cd follow_up
python simple_forecasts.py                      # about a minute
python repeated_runs.py submitted all 0 20      # procedure, inputs, first seed, number of seeds
python repeated_runs.py corrected all 0 20
python repeated_runs.py corrected price 0 10
python repeated_runs.py corrected price+indicators 0 10
python repeated_runs.py corrected price+news 0 10
WINDOW=10 python repeated_runs.py corrected all 0 10       # also with 20
python summary.py                               # tables, and results/summary.json
```

The forecasts of every training are in `results/`.
