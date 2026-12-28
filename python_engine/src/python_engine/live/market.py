"""Current prices, headlines and forecasts for the live page. All data come from Yahoo Finance without an account."""

from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import yfinance as yf
from pandas.tseries.holiday import (
    AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay, USMartinLutherKingJr, USMemorialDay, USPresidentsDay,
    USThanksgivingDay, nearest_workday, sunday_to_monday)

from src.python_engine.live import forecast as model

PRICES = ["Open", "High", "Low", "Close"]
SHOWN_DAYS = 520  # two years of daily prices
CHECKED_DAYS = 250  # past forecasts that are compared with the actual prices

_past = {}  # past forecasts, by market and last completed day


class NewYorkHolidays(AbstractHolidayCalendar):
    """Days on which the stock exchanges in New York are closed."""
    rules = [
        Holiday("New Year", month=1, day=1, observance=sunday_to_monday), USMartinLutherKingJr, USPresidentsDay,
        GoodFriday, USMemorialDay, Holiday("Juneteenth", month=6, day=19, observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday), USLaborDay, USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


class OtherHolidays(AbstractHolidayCalendar):
    """Days on which almost all other exchanges are closed. `usually_closed` finds further ones."""
    rules = [Holiday("New Year", month=1, day=1), GoodFriday, Holiday("Christmas", month=12, day=25)]


def usually_closed(day: date, traded: pd.DatetimeIndex) -> bool:
    """Whether there was no trading on this date in any earlier year in which it was a working day (at least two)."""
    earlier = [day - pd.DateOffset(years=back) for back in range(1, 6)]
    working = [d for d in earlier if d.weekday() < 5 and d >= traded[0]]
    return len(working) >= 2 and not any(d in traded for d in working)


def next_trading_days(last: date, count: int, kind: str, zone: str, traded: pd.DatetimeIndex) -> list:
    """The trading days after `last`. `traded` are the past ones. Cryptocurrencies trade every day."""
    if kind == "CRYPTOCURRENCY":
        return [last + timedelta(days=step) for step in range(1, count + 1)]
    end = last + timedelta(days=2 * count + 14)
    new_york = zone == "America/New_York"
    closed = (NewYorkHolidays() if new_york else OtherHolidays()).holidays(last, end)
    days = pd.bdate_range(last + timedelta(days=1), end)
    return [day.date() for day in days if day not in closed and (new_york or not usually_closed(day, traded))][:count]


def is_running(last: date, period: dict, now: datetime) -> bool:
    """Whether trading of the day `last` has not ended, so that its close is not known yet."""
    regular = (period or {}).get("regular")
    return bool(regular) and last == regular["start"].date() and now < regular["end"]


def daily_prices(symbol: str):
    ticker = yf.Ticker(symbol)
    prices = ticker.history(period="5y", interval="1d", auto_adjust=True)
    prices = prices[(prices[PRICES] > 0).all(axis=1)] if len(prices) else prices
    if prices.empty:
        raise ValueError(f"No prices found for {symbol}.")
    prices.index = prices.index.tz_localize(None).normalize()
    return prices[~prices.index.duplicated(keep="last")], ticker.history_metadata


def with_finished_day(prices: pd.DataFrame, about: dict, intraday: pd.DataFrame) -> pd.DataFrame:
    """Add the day that has just ended. Until its nightly update, Yahoo has no daily prices for it at many exchanges."""
    time, price = about.get("regularMarketTime"), about.get("regularMarketPrice")
    if intraday is None or time is None or not price or about.get("instrumentType") not in ("EQUITY", "ETF", "INDEX"):
        return prices
    day = intraday.index[-1].date()
    if day != time.date() or day <= prices.index[-1].date():
        return prices
    added = pd.DataFrame({"Open": intraday.Open.iloc[0], "High": max(intraday.High.max(), price),
                          "Low": min(intraday.Low.min(), price), "Close": float(price),
                          "Volume": intraday.Volume.sum()}, index=[pd.Timestamp(day)])
    return pd.concat([prices, added])


def rows(prices: pd.DataFrame, form: str) -> list:
    """[time, open, high, low, close, volume] for each row."""
    return [[time.strftime(form), *(round(float(v), 6) for v in values)]
            for time, values in zip(prices.index, prices[PRICES + ["Volume"]].fillna(0).to_numpy())]


def past_forecasts(symbol: str, complete: pd.DataFrame) -> dict:
    """Forecasts as they would have been made on each of the last 250 days, and how they compare with what followed."""
    key = (symbol, complete.index[-1], float(complete.Close.iloc[-1]))
    if key in _past:
        return _past[key]
    count = len(complete)
    days = np.arange(max(model.FIRST_DAY, count - 1 - CHECKED_DAYS), count - 1)
    changes = model.forecast(complete, days)
    close = complete.Close.to_numpy()
    prices = close[days, None, None] * np.exp(changes)
    result = {"next_day": [[complete.index[day + 1].strftime("%Y-%m-%d"), *map(float, line)]
                           for day, line in zip(days, prices[:, 0])], "check": None}
    if len(days) >= 60:
        week = days + model.HORIZON < count
        after = close[np.minimum(days + model.HORIZON, count - 1)]
        actual = np.log(close[days + 1] / close[days])
        result["check"] = {
            "days": len(days),
            "inside_day": float(np.mean((close[days + 1] >= prices[:, 0, 0]) & (close[days + 1] <= prices[:, 0, 2]))),
            "inside_week": float(np.mean((after >= prices[:, -1, 0])[week] & (after <= prices[:, -1, 2])[week])),
            "error": float(np.abs(actual - changes[:, 0, 1]).mean() * 100),
            "error_unchanged": float(np.abs(actual).mean() * 100),
        }
    for old in [k for k in _past if k[0] == symbol]:
        del _past[old]
    _past[key] = result
    return result


def last_session(symbol: str):
    """Prices of the running or the last trading day in steps of five minutes, and what Yahoo knows about the market."""
    ticker = yf.Ticker(symbol)
    prices = ticker.history(period="1d", interval="5m", auto_adjust=True)
    prices = prices[(prices[PRICES] > 0).all(axis=1)] if len(prices) else prices
    return (None, {}) if prices.empty else (prices, ticker.history_metadata)


def session_rows(prices: pd.DataFrame, about: dict) -> dict:
    period = (about.get("currentTradingPeriod") or {}).get("regular")
    slots = len(prices)
    if period and period["end"] > period["start"]:
        slots = max(slots, int((period["end"] - period["start"]).total_seconds() // 300))
    return {"date": prices.index[-1].strftime("%Y-%m-%d"), "slots": slots, "prices": rows(prices, "%H:%M")}


def live(symbol: str, now: datetime = None) -> dict:
    """Everything that the live page shows for a market."""
    symbol = symbol.strip().upper()
    now = now or datetime.now(timezone.utc)
    with ThreadPoolExecutor(2) as pool:
        session = pool.submit(last_session, symbol)
        prices, about = daily_prices(symbol)
        intraday, about_session = session.result()
    prices = with_finished_day(prices, about, intraday)
    kind, zone = about.get("instrumentType"), about.get("exchangeTimezoneName")
    period = about.get("currentTradingPeriod")
    running = is_running(prices.index[-1].date(), period, now)
    complete = prices.iloc[:-1] if running else prices
    time = about.get("regularMarketTime")
    result = {
        "status": "success", "symbol": symbol, "name": about.get("longName") or about.get("shortName") or symbol,
        "exchange": about.get("fullExchangeName") or "", "currency": about.get("currency") or "", "running": running,
        "time": time.astimezone(timezone.utc).isoformat() if time is not None else None,
        "price": float(prices.Close.iloc[-1]),
        "previous": float(prices.Close.iloc[-2]) if len(prices) > 1 else None,
        "daily": rows(prices.iloc[-SHOWN_DAYS:], "%Y-%m-%d"), "session": None if intraday is None else session_rows(intraday, about_session), "forecast": None, "past": None,
    }
    if len(complete) > model.FIRST_DAY:
        close = float(complete.Close.iloc[-1])
        lines = close * np.exp(model.forecast(complete, [len(complete) - 1])[0])
        last = prices.index[-1].date()  # the first day of the forecast, if it is still running
        days = ([last] if running else []) + next_trading_days(last, model.HORIZON - running, kind, zone, prices.index)
        result["forecast"] = {
            "from": complete.index[-1].strftime("%Y-%m-%d"), "close": close,
            "days": [[day.isoformat(), *map(float, line)] for day, line in zip(days, lines)],
        }
        result["past"] = past_forecasts(symbol, complete)
    return result


def latest(closes: pd.Series, about: dict) -> tuple:
    """The last price and the close before it. The close of a day that has just ended can be missing."""
    known = closes.dropna()
    price, time = about.get("regularMarketPrice"), about.get("regularMarketTime")
    if price and time is not None and known.index[-1].date() < time.date():
        return float(price), float(known.iloc[-1])
    return float(known.iloc[-1]), float(known.iloc[-2])


def quotes(symbols: list) -> dict:
    """Last price and change since the previous close. A market without prices is left out."""
    def quote(symbol):
        try:
            ticker = yf.Ticker(symbol)
            closes = ticker.history(period="5d", interval="1d", auto_adjust=True).Close
            price, previous = latest(closes, ticker.history_metadata)
            return [symbol, price, (price / previous - 1) * 100]
        except Exception:
            return None

    with ThreadPoolExecutor(4) as pool:
        return {"status": "success", "quotes": [q for q in pool.map(quote, symbols) if q]}


def search(text: str) -> dict:
    found = yf.Search(text, max_results=8, news_count=0).quotes
    return {"status": "success", "markets": [
        [q["symbol"], q.get("shortname") or q.get("longname") or "", q.get("exchDisp") or ""] for q in found]}


def headlines(symbol: str) -> dict:
    from src.python_engine.fetch_data.News.yahoo_fetch import fetch_ticker_news

    articles = sorted(fetch_ticker_news(symbol, days=7).articles, key=lambda a: a.pub_date, reverse=True)
    return {"status": "success", "headlines": [
        [a.title, a.publisher, a.pub_date.isoformat(), a.link] for a in articles[:8]]}
