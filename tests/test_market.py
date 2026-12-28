"""The days and prices of the live page. Needs the packages of the application, and is skipped without them."""

import importlib.util
import sys
import unittest
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python_engine"))
INSTALLED = all(importlib.util.find_spec(name) for name in ("torch", "yfinance"))
if INSTALLED:
    from src.python_engine.live import market

COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


@unittest.skipUnless(INSTALLED, "needs the packages of the application")
class Market(unittest.TestCase):
    def setUp(self):
        self.daily = pd.DataFrame([[10, 12, 9, 11, 500]], columns=COLUMNS, index=[pd.Timestamp("2026-12-25")])
        self.intraday = pd.DataFrame([[11, 13, 11, 12, 100], [12, 12, 10, 10.5, 200]], columns=COLUMNS,
                                     index=pd.to_datetime(["2026-12-28 09:00", "2026-12-28 15:20"]).tz_localize("Asia/Tokyo"))
        self.about = {"instrumentType": "EQUITY", "regularMarketPrice": 10.8,
                      "regularMarketTime": pd.Timestamp("2026-12-28 15:30", tz="Asia/Tokyo")}

    def test_day_that_has_just_ended_is_added(self):
        prices = market.with_finished_day(self.daily, self.about, self.intraday)
        self.assertEqual(prices.index[-1], pd.Timestamp("2026-12-28"))
        self.assertEqual(prices.iloc[-1].tolist(), [11, 13, 10, 10.8, 300])

    def test_known_day_is_not_added_again(self):
        prices = market.with_finished_day(self.daily, self.about, self.intraday)
        self.assertIs(market.with_finished_day(prices, self.about, self.intraday), prices)

    def test_nothing_is_added_without_a_price_of_that_day(self):
        self.about["regularMarketTime"] = pd.Timestamp("2026-12-25 15:30", tz="Asia/Tokyo")
        for intraday in (self.intraday, None):
            self.assertIs(market.with_finished_day(self.daily, self.about, intraday), self.daily)

    def test_quote_uses_the_day_that_has_just_ended(self):
        closes = pd.Series([9, 11, float("nan")], pd.to_datetime(["2026-12-24", "2026-12-25", "2026-12-28"]))
        self.assertEqual(market.latest(closes, self.about), (10.8, 11))
        self.assertEqual(market.latest(closes, {}), (11, 9))

    def test_fixed_holidays_are_learned_from_the_past(self):
        traded = pd.bdate_range("2021-12-28", "2026-12-28")
        traded = traded[~((traded.month == 12) & (traded.day == 31))]
        days = market.next_trading_days(date(2026, 12, 28), 3, "EQUITY", "Europe/Berlin", traded)
        self.assertEqual(days, [date(2026, 12, 29), date(2026, 12, 30), date(2027, 1, 4)])
        everywhere = market.next_trading_days(date(2026, 12, 28), 3, "EQUITY", "America/New_York", traded)
        self.assertEqual(everywhere[-1], date(2026, 12, 31))


if __name__ == "__main__":
    unittest.main()
