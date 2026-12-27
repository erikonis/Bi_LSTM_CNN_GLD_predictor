"""Tests of the data split and of the simulated trading.

They use the code of the application (python_engine) and of the follow-up (follow_up). Needs
numpy, pandas, pyarrow, matplotlib and torch.
"""

import sys
import types
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "python_engine"), str(ROOT / "follow_up")]
# The table viewer and the library of indicators are imported, but not used by these tests.
for name in ("dtale", "pandas_ta"):
    sys.modules.setdefault(name, types.ModuleType(name))

import common  # noqa: E402
from src.python_engine.training.analysis import backtest_with_costs  # noqa: E402
from src.python_engine.training.dataset_former import MarketDataset  # noqa: E402

WINDOW = 5
FIRST_YEAR, LAST_YEAR = 2011, 2020


def small_dataset():
    """Ten years of days. The close price of a day is its number, so targets are easy to check."""
    dates = pd.bdate_range(f"{FIRST_YEAR}-01-01", f"{LAST_YEAR}-12-31")
    number = np.arange(len(dates), dtype=float)
    frame = pd.DataFrame({"Date": dates, "Year": dates.year, "Close": number, "News": number})
    return MarketDataset("TEST", frame, market_cols=["Close"], sent_cols=["News"],
                         target_cols=["Close"], new_target_cols_names=["Target"],
                         lookback_window=WINDOW)


def folds(data, setting):
    """The years of training, validation and test in each fold, and the indices of the days."""
    with redirect_stdout(StringIO()):
        for *loaders, test_year in data.get_loaders(training_setting=setting):
            indices = [loader.dataset.indices for loader in loaders]
            years = [sorted(set(data.years[data.valid_indices[i]].tolist())) for i in indices]
            yield years, indices, test_year


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.data = small_dataset()

    def test_expanding_folds(self):
        result = list(folds(self.data, "expand"))
        self.assertEqual([test_year for _, _, test_year in result], [2017, 2018, 2019, 2020])
        for (train, validation, test), _, test_year in result:
            self.assertEqual(train, list(range(FIRST_YEAR, test_year - 1)))
            self.assertEqual(validation, [test_year - 1])
            self.assertEqual(test, [test_year])

    def test_sliding_folds_have_the_same_length(self):
        result = [years for years, _, _ in folds(self.data, "slide")]
        self.assertEqual([train[0] for train, _, _ in result], [2011, 2012, 2013, 2014])
        self.assertEqual({len(train) for train, _, _ in result}, {5})

    def test_days_are_in_order_and_used_once(self):
        for setting in ("expand", "slide"):
            for _, (train, validation, test), _ in folds(self.data, setting):
                self.assertLess(max(train), min(validation))
                self.assertLess(max(validation), min(test))

    def test_unknown_split_is_refused(self):
        with self.assertRaises(ValueError):
            next(self.data.get_loaders(training_setting="random"))

    def test_window_ends_the_day_before_its_target(self):
        market, news, target, _ = self.data[0]
        self.assertEqual(market[:, 0].tolist(), [1, 2, 3, 4, 5])
        self.assertEqual(news[:, 0].tolist(), [1, 2, 3, 4, 5])
        self.assertEqual(target.tolist(), [6])

    def test_folds_of_the_follow_up(self):
        data = common.Dataset()
        for year in common.TEST_YEARS:
            train, validation, test = data.fold(year)
            self.assertEqual(set(data.years[test]), {year})
            self.assertEqual(set(data.years[validation]), {year - 1})
            self.assertLess(max(train), min(validation))
            self.assertLess(max(validation), min(test))


class BacktestTests(unittest.TestCase):
    """Forecasts and returns are log returns in percent, in arrays with one column."""

    def run_backtest(self, forecast, actual, fee=0.01):
        return backtest_with_costs(np.array(forecast, float)[:, None],
                                   np.array(actual, float)[:, None], fee=fee)

    def test_without_a_signal_the_capital_stays(self):
        result = self.run_backtest([0, 0, 0], [5, -5, 5])
        self.assertEqual(result["num_trades"], 0)
        self.assertEqual(result["equity_curve"].tolist(), [1000, 1000, 1000])

    def test_rising_forecast_pays_one_fee(self):
        result = self.run_backtest([1, 1, 1], [2, -1, 3])
        self.assertEqual(result["num_trades"], 1)
        self.assertAlmostEqual(result["final_value"], 1000 * 0.99 * np.exp(0.04))
        self.assertAlmostEqual(result["buy_and_hold"][-1], 1000 * np.exp(0.04))

    def test_change_of_direction_pays_again(self):
        # Long on a rising day, then short on a falling day: both days win, each after a fee.
        result = self.run_backtest([1, -1], [2, -3])
        self.assertEqual(result["num_trades"], 2)
        self.assertAlmostEqual(result["final_value"], 1000 * 0.99**2 * np.exp(0.05))

    def test_sharpe_ratio(self):
        result = self.run_backtest([1, 1, 1], [0, 1, 2], fee=0)
        returns = np.exp([0.01, 0.02]) - 1
        self.assertAlmostEqual(result["sharpe_ratio"],
                               np.sqrt(252) * returns.mean() / returns.std(), places=3)

    def test_follow_up_uses_the_same_strategy(self):
        random = np.random.default_rng(0)
        forecast, actual = random.normal(0, 1, 250), random.normal(0, 1, 250)
        result = self.run_backtest(forecast, actual, fee=0.0005)
        growth = 1 + common.daily_strategy(forecast, actual)
        np.testing.assert_allclose(result["equity_curve"], 1000 * np.cumprod(growth))
        self.assertAlmostEqual(result["sharpe_ratio"], common.metrics(forecast, actual)["sharpe"],
                               places=4)


if __name__ == "__main__":
    unittest.main()
