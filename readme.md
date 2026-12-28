# Gold Price Forecast with a Neural Network (BSP3)

[![Tests](https://github.com/erikonis/Bi_LSTM_CNN_GLD_predictor/actions/workflows/tests.yml/badge.svg)](https://github.com/erikonis/Bi_LSTM_CNN_GLD_predictor/actions/workflows/tests.yml)

Can a neural network predict the price of gold on the next day from past prices, technical indicators and news? This
project trains one on ten years of the gold fund GLD and makes it usable in a desktop application.

**The answer is no. Over the five test years, the network does not predict the next day better than the assumption
that the price stays the same.**

| Forecast | Mean absolute error, 2021 to 2025 | Correct direction |
|---|---|---|
| Unchanged price | 0.733 percentage points | |
| Mean of the past | 0.731 | 53.5% |
| Network as submitted, 20 trainings | 0.785 | 51.6% |
| Network corrected, 20 trainings | 0.732 | 53.2% |

As submitted, the network is worse than the unchanged price in all 20 trainings. After the correction of an error in the
training, it is neither better nor worse (Diebold-Mariano test).

A [comparison in the browser](https://erikonis.github.io/projects/gold-price-forecast/#follow-up-forecast-of-the-range) lets
you forecast the direction yourself, next to the range that a later network of this project expects.

The simulated profit depends strongly on the random seed. For 2021, the Sharpe ratio lies between -2.37 and 1.54 in 20
repeated trainings, and the report has 1.55.

The project was submitted in January 2026 as Bachelor Semester Project at the University of Luxembourg. The tag
`submitted` marks the code of that time, and the [report](project_report.pdf) describes the method. The comparison
above is a follow-up of December 2026. Its method, corrections and full results are in
[`follow_up/`](follow_up/README.md).

[Project page](https://erikonis.github.io/projects/gold-price-forecast/)

## Method

1. **Data.** Prices and volume of each trading day from 30 November 2015 to 30 November 2025, technical indicators, and
   the mean sentiment of the news of a day, calculated with FinBERT. After removing correlated ones, 11 inputs remain.
2. **Network.** The inputs of 30 days are joined first (early fusion). A one-dimensional convolution extracts local
   patterns, and a bidirectional LSTM processes their sequence. A variant with self-attention is included.
3. **Target.** The logarithmic change of the closing price to the next day. The network can also predict open, high, low
   and close together. The Huber loss is then extended by penalties for impossible combinations, such as a high below
   the low.
4. **Test.** Five folds with an expanding window. Each fold trains on all earlier years, validates on the next year, and
   tests on the year after it.

## Application

![Live page with the price of gold, daily candles, and the expected range of the next five days](images/live.png)

**Live.** The page shows the current price of a market and draws the forecast for the next five trading days into the
chart. Nothing has to be entered: prices, forecast and headlines are loaded from Yahoo Finance and refreshed every 30
seconds. Any market of Yahoo Finance can be found by its name, for example a stock, a fund, a currency or a
cryptocurrency.

The forecast consists of an expected price and a range that should contain the closing price in 8 of 10 cases. The page
also shows the ranges that were forecast for past days, and how often they were right for the selected market. The
networks for this page have the architecture of the project, but they were trained on 41 markets, and their target is
the range. On prices since 2025, the range contained 80% of the closing prices of 55 markets, but only 74% of those of the
gold fund. It is slightly more accurate than a range from the recent volatility, and as accurate as a simple regression.
The expected price is not more accurate than the assumption that the price stays the same
([details](live_model/README.md#result)).

**Stored networks, Training, Networks and data.** These pages belong to the original project:

- predict the next price of gold with a stored network, from prices that are filled in automatically,
- train a network with a chosen architecture and parameters, with optional selection of the inputs, and delete stored
  networks,
- update the prices and news of the dataset.

Each training stores these evaluations:

- mean absolute error, root mean squared error, share of correct directions, and share of forecasts within 0.2%,
- simulated trading with fees, with Sharpe ratio, equity curve and drawdown for a capital of $1,000,
- saliency maps, the importance of each input when its values are shuffled, the importance of past days, and the
  distribution of the errors.

The network included in `data/models/GLD` was trained with the wrong target and repeats the change of today
([details](follow_up/README.md#what-was-corrected)). Its output is not a forecast.

The interface is written in Java (JavaFX). It starts a Python process with PyTorch and exchanges messages with it over
two local sockets.

## Run the application

Java 17 or newer and an internet connection are required. The first start downloads the Python packages, which can take
some minutes. The language model for the news (440 MB) is downloaded with the first forecast of a stored network or the
first update of the dataset. The live page does not need it.

**Windows:** Start `run.bat`. The package manager [uv](https://docs.astral.sh/uv/) is included in `bin/`.

**Linux and macOS:** Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and a Java Development Kit
(JDK), and start `./launch.sh`. The first start builds the interface, because the program in `java_brain/target` contains
the window library for Windows only. The window was tested on Linux. On Windows its start was tested, and on macOS the
build and the tests.

**Problems:** If a Python module is missing, delete `python_engine/.venv` and start again. If the application does not
react, look for remaining `java` or `python` processes. The folder `logs/` contains `java_gui.log` for the interface,
`python_engine.log` for networks and data, and `comms.log` for the connection between both.

**News:** Yahoo lists only the latest articles. Days without a listed article are stored as neutral when the dataset is
updated.

## Tests

The tests check that the years for training, validation and test never overlap, that a window ends before its target, and
the arithmetic of the simulated trading. They also check that the news of the last day reach the network, and that a
live forecast uses only earlier prices and does not take a running day for a completed one.

```bash
pip install numpy pandas pyarrow matplotlib torch
python -m unittest discover -s tests -v
```

## Contents

| Folder | Content |
|---|---|
| `follow_up/` | Comparison with simple forecasts, repeated trainings, results |
| `live_model/` | Training and test of the networks for the live page |
| `python_engine/` | Data, networks, training and prediction |
| `java_brain/` | Interface, and control of the Python process |
| `data/` | Dataset, news sentiment, and the included networks |
| `config/` | List of the available networks |
| `tests/` | Automatic tests |
| `other/` | Results and scripts used for the report |

## Licence

[MIT](LICENSE)
