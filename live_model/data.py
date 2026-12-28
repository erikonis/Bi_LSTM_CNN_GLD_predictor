"""Daily prices of the markets for training and test, from Yahoo Finance. They are stored in live_model/prices/ (not in Git)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER.parent / "python_engine"))
from src.python_engine.live import forecast as model  # noqa: E402

TRAINING = ("GLD SLV USO DBA SPY QQQ IWM DIA EFA EEM EWJ EWG TLT IEF LQD HYG VNQ XLE XLF XLK XLU GDX FXE FXY "
            "AAPL MSFT AMZN NVDA JPM XOM KO JNJ WMT PG BA CAT DIS INTC PFE T BTC-USD").split()
# Not used for training: does it also work for markets the networks have never seen?
UNSEEN = "PPLT XLV EWU EWZ FXB GOOGL MCD NKE CVX HD V ETH-USD CL=F ^STOXX50E".split()
PARTS = {"training": ("2005-01-01", "2022-12-31"), "choice": ("2023-01-01", "2024-12-31"),
         "test": ("2025-01-01", "2026-12-31")}


def load(market: str) -> pd.DataFrame:
    path = FOLDER / "prices" / f"{market}.parquet"
    if not path.exists():
        import yfinance

        path.parent.mkdir(exist_ok=True)
        frame = yfinance.Ticker(market).history(start="2003-06-01", end="2026-12-25", auto_adjust=True)
        frame.index = frame.index.tz_localize(None).normalize()
        frame[["Open", "High", "Low", "Close", "Volume"]].to_parquet(path)
    frame = pd.read_parquet(path)
    return frame[(frame[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]


def targets(prices: pd.DataFrame, days) -> np.ndarray:
    """Log change of the close from each day to the five days after it."""
    close = np.log(prices.Close.to_numpy())
    return np.stack([close[days + step] - close[days] for step in range(1, model.HORIZON + 1)], axis=1)


def days_of(prices: pd.DataFrame, part: str) -> np.ndarray:
    """Days of a part. The last target of a part lies in the same part."""
    first, last = PARTS[part]
    inside = np.flatnonzero((prices.index >= first) & (prices.index <= last))
    inside = inside[inside >= model.FIRST_DAY]
    return inside[: -model.HORIZON] if len(inside) else inside
