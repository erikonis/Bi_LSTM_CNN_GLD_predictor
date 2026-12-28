# Networks of the live page

December 2026. The live page of the application forecasts a range: the closing prices of the next five trading days lie
between its limits in 80% of the cases, and above and below it in 10% each. The reason for this target is in
[`follow_up/`](../follow_up/README.md): the direction of the next day could not be predicted, while the size of the
price changes follows patterns that last for weeks.

| | |
|---|---|
| Architecture | the one of the project (convolution, then bidirectional LSTM), smaller, mean of five trainings |
| Inputs | open, high, low, close, volume and volatility of the last days, in units of the volatility of 60 days |
| Output | 10%, 50% and 90% quantile of the change of the close after one to five days |
| Loss | quantile loss |
| Training | 41 markets together, 2005 to 2022 |
| Choice of the epoch | the same markets, 2023 and 2024 |
| Test | 2025 and 2026, once, on the same markets and on 14 others |

## Result

The range contains about the intended share of the prices, except for gold, where it was too narrow in these two years:

| Share of prices inside the range (intended: 80%) | after 1 day | after 5 days |
|---|---|---|
| 41 training markets | 80.6% | 79.2% |
| 14 other markets | 80.5% | 79.1% |
| GLD | 76.0% | 72.8% |

The quantile loss of the two limits is compared with three simple ranges around the unchanged price. Negative numbers
mean that the network is better. The brackets contain 95% intervals from 2,000 random samples of blocks of 20 days.

| Change of the loss compared with | 41 training markets | 14 other markets | GLD |
|---|---|---|---|
| volatility of the last 60 days | -1.9% [-3.2, -0.6] | -1.1% [-2.4, -0.1] | -2.5% [-5.4, 0.2] |
| weighted volatility (0.94 for each day) | -1.7% [-2.4, -0.8] | -1.6% [-2.5, -0.8] | -0.1% [-2.2, 2.1] |
| regression on the volatility of the last day, week, month and quarter | -0.3% [-0.9, 0.4] | -0.4% [-1.0, 0.4] | 1.1% [-1.7, 4.5] |

- The network forecasts the range slightly but significantly better than the usual volatilities, also for markets that
  were not in the training.
- It is not significantly better than the regression, which has five coefficients for each day. For this task, the
  network is therefore not necessary. It is used because the application is about it.
- The expected price in the middle of the range has the same error as the unchanged price (0.5% lower on the training
  markets, 0.1% on the others). It says nothing useful about the direction.

All numbers are in [`results.json`](results.json).

## Why the range was too narrow for gold

The share of 74% (mean of the five days) is not explained by chance: its 95% interval is 67% to 79%. GLD has the lowest
share of all 55 markets, and the funds for silver, platinum and gold mines are among the lowest seven. Most of the
misses are above the range. After five days, 17% of the prices were above it and 11% below, as gold rose strongly in
these two years.

## Attempts to improve the range

Both were judged on 2023 and 2024 only, by a rule that was set before. As neither lowered the loss, the networks and the
range stay as they are, and the test years were not used again. The script is [`trials.py`](trials.py).

| 41 training markets, 2023 and 2024 | Change of the loss | Mean distance of a market from 80% |
|---|---|---|
| Network | | 1.8 points |
| Correction after each hit or miss, small steps (0.01) | +0.3% | 0.8 points |
| Correction after each hit or miss, large steps (0.08) | +2.6% | 0.4 points |
| Mean of network and regression | +0.1% | 1.8 points |

With the correction, the range becomes wider after a price outside it and narrower after a price inside. The shares of
the single markets then come closer to 80%, but the range is wide on the wrong days, and the loss rises.

## Repeat it

The prices are loaded from Yahoo Finance and stored in `live_model/prices/`. The training takes about half an hour on
three processor cores.

```bash
cd live_model
../python_engine/.venv/bin/python train.py    # writes data/models/live/networks.pt
../python_engine/.venv/bin/python test.py     # writes results.json
../python_engine/.venv/bin/python trials.py   # prints the table of the attempts
```

On Windows, Python is in `..\python_engine\.venv\Scripts\python.exe`.
