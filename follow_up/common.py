"""Data, folds and metrics shared by the follow-up experiments.

The folds, inputs and metrics are those of the submitted report: 30-day windows, five
expanding folds with the test years 2021 to 2025, and the year before each test year for
validation.
"""

from pathlib import Path

import os
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = Path(__file__).resolve().parent / "results"
WINDOW = int(os.environ.get("WINDOW", 30))
TEST_YEARS = (2021, 2022, 2023, 2024, 2025)
LAST_DAY = "2025-11-26"  # the last day whose target the report used

PRICE = ["Log_Ret_Open", "Log_Ret_High", "Log_Ret_Low", "Log_Ret_Close", "Volume_Z"]
INDICATORS = ["MACD_Z", "ATR_Pct", "BB_Low_Rel", "BB_High_Rel"]
NEWS = ["Sentiment", "News_Vol_Z"]
INPUTS = PRICE + INDICATORS + NEWS
TARGET = "Target_Close_Norm"  # log return of the next day, in percent


class Dataset:
    """Windows of past days and the return of the day after each window."""

    def __init__(self, inputs=INPUTS):
        frame = pd.read_parquet(ROOT / "data/processed/datasets/GLD/dataframe.parquet")
        # The application appended some days more than once after the report.
        frame = frame.drop_duplicates("Date", keep="first")
        frame = frame[frame.Date <= LAST_DAY].reset_index(drop=True)
        self.frame = frame
        self.inputs = list(inputs)
        self.days = np.arange(WINDOW, len(frame))
        values = frame[self.inputs].to_numpy(np.float32)
        self.x = np.stack([values[d - WINDOW + 1 : d + 1] for d in self.days])
        self.y = frame[TARGET].to_numpy(np.float32)[self.days]
        self.years = frame.Year.to_numpy()[self.days]

    def fold(self, test_year):
        """Indices of the training, validation and test windows."""
        return (
            np.flatnonzero(self.years < test_year - 1),
            np.flatnonzero(self.years == test_year - 1),
            np.flatnonzero(self.years == test_year),
        )


def daily_strategy(forecast, actual, threshold=0.001, fee=0.0005):
    """Daily returns of the report's strategy: long above the threshold, short below it."""
    position = np.where(forecast > threshold, 1, np.where(forecast < -threshold, -1, 0))
    changed = position != np.concatenate([[0], position[:-1]])
    growth = np.exp(position * actual / 100) * np.where(changed, 1 - fee, 1)
    return growth - 1


def metrics(forecast, actual):
    """MAE in percentage points, share of correct signs, and the yearly Sharpe ratio."""
    returns = daily_strategy(forecast, actual)[1:]
    spread = returns.std()
    return {
        "mae": float(np.abs(forecast - actual).mean()),
        "direction": float((np.sign(forecast) == np.sign(actual)).mean()),
        "sharpe": float(np.sqrt(252) * returns.mean() / spread) if spread > 0 else 0.0,
    }


def diebold_mariano(errors_a, errors_b):
    """Two-sided test of equal absolute error, for forecasts one day ahead.

    Returns the mean difference (negative: the first forecast is better) and the p value.
    """
    from scipy.stats import t

    difference = np.abs(errors_a) - np.abs(errors_b)
    n = len(difference)
    statistic = difference.mean() / np.sqrt(difference.var(ddof=1) / n)
    return float(difference.mean()), float(2 * t.sf(abs(statistic), n - 1))
