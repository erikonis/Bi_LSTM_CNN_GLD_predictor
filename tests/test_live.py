"""The live page: a forecast uses only earlier prices, and a running day is not taken for a completed one."""

import importlib.util
import sys
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python_engine"))

for name in ("yfinance", "trafilatura", "pandas_ta"):
    if name not in sys.modules and importlib.util.find_spec(name) is None:
        sys.modules[name] = mock.MagicMock()

from src.python_engine.live import forecast, market  # noqa: E402

COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
LAST = "2026-12-22"


def prices(count=420, seed=1):
    random = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(random.normal(0, 0.01, count)))
    start = close * np.exp(random.normal(0, 0.004, count))
    return pd.DataFrame({
        "Open": start, "Close": close, "Volume": random.uniform(1e6, 2e6, count),
        "High": np.maximum(start, close) * 1.004, "Low": np.minimum(start, close) * 0.996,
    }, index=pd.bdate_range(end=LAST, periods=count))


class Forecast(unittest.TestCase):
    def test_uses_only_earlier_prices(self):
        complete, day = prices(), 350
        changed = complete.copy()
        changed.iloc[day + 1:] *= 3
        np.testing.assert_array_equal(forecast.forecast(complete, [day]), forecast.forecast(changed, [day]))

    def test_the_last_day_matters(self):
        complete = prices()
        changed = complete.copy()
        changed.iloc[-1, changed.columns.get_loc("Close")] *= 1.03
        day = [len(complete) - 1]
        self.assertFalse(np.allclose(forecast.forecast(complete, day), forecast.forecast(changed, day)))

    def test_is_independent_of_the_currency_unit(self):
        complete = prices()
        other = complete.copy()
        other[["Open", "High", "Low", "Close"]] *= 150
        np.testing.assert_allclose(forecast.forecast(complete, [400]), forecast.forecast(other, [400]), rtol=1e-4)

    def test_limits_lie_around_the_expected_price(self):
        low, middle, high = np.moveaxis(forecast.forecast(prices(), range(300, 420)), 2, 0)
        self.assertTrue((low < middle).all() and (middle < high).all())

    def test_a_market_without_volume_has_a_forecast(self):
        self.assertTrue(np.isfinite(forecast.forecast(prices().assign(Volume=0), [400])).all())


TRADED = pd.bdate_range("2021-12-23", "2026-12-23")


class TradingDays(unittest.TestCase):
    def test_weekends_and_holidays_in_new_york(self):
        days = market.next_trading_days(date(2026, 12, 23), 5, "ETF", "America/New_York", TRADED)
        self.assertEqual([d.isoformat() for d in days],
                         ["2026-12-24", "2026-12-28", "2026-12-29", "2026-12-30", "2026-12-31"])
        self.assertEqual(market.next_trading_days(date(2026, 12, 31), 1, "ETF", "America/New_York", TRADED), [date(2027, 1, 4)])
        self.assertNotIn(date(2027, 3, 26), market.next_trading_days(date(2027, 3, 25), 5, "ETF", "America/New_York", TRADED))

    def test_cryptocurrencies_trade_every_day(self):
        days = market.next_trading_days(date(2026, 12, 24), 3, "CRYPTOCURRENCY", "UTC", TRADED)
        self.assertEqual(days, [date(2026, 12, 25), date(2026, 12, 26), date(2026, 12, 27)])

    def test_fixed_holidays_are_learned_from_the_past(self):
        traded = pd.bdate_range("2021-12-28", "2026-12-28")
        traded = traded[~((traded.month == 12) & (traded.day == 31))]
        days = market.next_trading_days(date(2026, 12, 28), 3, "EQUITY", "Europe/Berlin", traded)
        self.assertEqual(days, [date(2026, 12, 29), date(2026, 12, 30), date(2027, 1, 4)])
        everywhere = market.next_trading_days(date(2026, 12, 28), 3, "EQUITY", "America/New_York", traded)
        self.assertEqual(everywhere[-1], date(2026, 12, 31))


class FinishedDay(unittest.TestCase):
    """Yahoo has no daily prices yet for a day that has just ended."""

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


class Live(unittest.TestCase):
    """The last row of the prices is 22 December, on which trading ends at 21:00 UTC."""

    def live(self, hour):
        regular = {"start": pd.Timestamp("2026-12-22 09:30", tz="America/New_York"),
                   "end": pd.Timestamp("2026-12-22 16:00", tz="America/New_York")}
        ticker = mock.MagicMock()
        ticker.history.side_effect = lambda **_: prices().tz_localize("America/New_York")
        ticker.history_metadata = {
            "longName": "A fund", "instrumentType": "ETF", "exchangeTimezoneName": "America/New_York",
            "regularMarketTime": regular["start"], "currentTradingPeriod": {"regular": regular}}
        with mock.patch.object(market.yf, "Ticker", return_value=ticker):
            return market.live("abc", now=datetime(2026, 12, 22, hour, tzinfo=timezone.utc))

    def test_while_trading_the_forecast_starts_at_the_close_before(self):
        result = self.live(hour=17)
        self.assertTrue(result["running"])
        self.assertEqual(result["forecast"]["from"], "2026-12-21")
        self.assertEqual(result["forecast"]["days"][0][0], LAST)
        self.assertEqual(result["past"]["next_day"][-1][0], "2026-12-21")

    def test_the_running_day_is_the_first_after_holidays(self):
        with mock.patch(f"{__name__}.prices", return_value=prices().drop(pd.Timestamp("2026-12-21"))):
            result = self.live(hour=17)
        self.assertEqual(result["forecast"]["from"], "2026-12-18")
        self.assertEqual([day[0] for day in result["forecast"]["days"]][:2], [LAST, "2026-12-23"])

    def test_after_trading_the_forecast_starts_at_the_last_close(self):
        result = self.live(hour=22)
        self.assertFalse(result["running"])
        self.assertEqual(result["forecast"]["from"], LAST)
        self.assertEqual(result["forecast"]["days"][0][0], "2026-12-23")
        self.assertEqual(result["past"]["next_day"][-1][0], LAST)

    def test_past_forecasts_equal_those_of_their_day(self):
        complete = prices()
        past = self.live(hour=22)["past"]["next_day"][-1]
        change = forecast.forecast(complete.iloc[:-1], [len(complete) - 2])[0, 0]
        np.testing.assert_allclose(past[1:], complete.Close.iloc[-2] * np.exp(change), rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
