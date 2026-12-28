"""Forecast of the next five trading days from daily prices only.

The networks have the architecture of the report. For each day they give three values of the change since the last
close: the median, and the limits between which 80% of the changes are expected. All inputs and outputs are divided by
the recent volatility, so the same networks can be used for any market. `live_model/` trains and tests them.
"""

from functools import lru_cache

import numpy as np
import pandas as pd
import torch

from src.python_engine.training.models import PredictorBiLSTMcnn
from src.utils.paths import MODELS_DIR

WEIGHTS = MODELS_DIR / "live" / "networks.pt"
WINDOW, HORIZON = 30, 5
QUANTILES = (0.1, 0.5, 0.9)
FEATURES = ("Open", "High", "Low", "Close", "Volume", "Volatility")
SHORT, LONG = 60, 250  # days for the scale, and for the usual volatility
FIRST_DAY = LONG + 1  # the first day with all inputs


def new_network():
    return PredictorBiLSTMcnn(len(FEATURES), 0, hidden_dim=48, target_dim=HORIZON * len(QUANTILES), dropout_rate=0.2)


def scale(prices: pd.DataFrame) -> pd.Series:
    """Standard deviation of the daily changes in the last 60 days, known at the end of each day."""
    return np.log(prices.Close).diff().rolling(SHORT).std()


def inputs(prices: pd.DataFrame, days) -> np.ndarray:
    """The windows of 30 days that end with each of `days` (row numbers)."""
    log = np.log(prices[["Open", "High", "Low", "Close"]])
    changes = log.sub(log.Close.shift(1), axis=0).to_numpy()
    volume = np.log(prices.Volume.where(prices.Volume > 0))
    volume = ((volume - volume.rolling(SHORT).mean()) / volume.rolling(SHORT).std()).clip(-4, 4).fillna(0).to_numpy()
    size = scale(prices)
    phase = np.log(size / np.log(prices.Close).diff().rolling(LONG).std()).to_numpy()
    size = size.to_numpy()
    windows = np.empty((len(days), WINDOW, len(FEATURES)), np.float32)
    for row, day in enumerate(days):
        past = slice(day - WINDOW + 1, day + 1)
        windows[row, :, :4] = np.clip(changes[past] / size[day], -8, 8)
        windows[row, :, 4] = volume[past]
        windows[row, :, 5] = phase[day]
    return windows


def output(network, x: torch.Tensor) -> torch.Tensor:
    """Changes in units of the scale, shape (days, horizon, quantile). The limits cannot cross the median."""
    raw = network(x, x[:, :, :0]).view(-1, HORIZON, len(QUANTILES))
    width = torch.nn.functional.softplus(raw)
    middle = raw[:, :, 1]
    return torch.stack([middle - width[:, :, 0], middle, middle + width[:, :, 2]], dim=2)


@lru_cache(maxsize=1)
def networks() -> list:
    result = []
    for state in torch.load(WEIGHTS, map_location="cpu", weights_only=True):
        network = new_network()
        network.load_state_dict(state)
        result.append(network.eval())
    return result


def forecast(prices: pd.DataFrame, days) -> np.ndarray:
    """Expected log changes after each of `days`, shape (days, horizon, quantile): the mean of all networks."""
    days = np.asarray(days)
    if len(days) == 0:
        return np.empty((0, HORIZON, len(QUANTILES)))
    x = torch.from_numpy(inputs(prices, days))
    with torch.no_grad():
        changes = torch.stack([output(network, x) for network in networks()]).mean(0).numpy()
    return changes * scale(prices).to_numpy()[days, None, None]
