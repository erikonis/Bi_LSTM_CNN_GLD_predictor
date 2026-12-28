"""Compares the networks of the live page with simple forecasts on 2025 and 2026. Writes results.json.

The simple forecasts all expect an unchanged price. Their range is a volatility, multiplied by factors that give the
right shares on the training years:

60 days      standard deviation of the last 60 days
weighted     standard deviation with exponentially falling weights (0.94 for each day)
regression   volatility of the next days, from the volatility of the last day, week, month and quarter

The loss is the quantile loss of the two limits: it is low if the range is narrow and still contains 80% of the prices.
"""

import json

import numpy as np
import pandas as pd

import data
from data import model

OUTER = [0, 2]  # the lower and the upper limit
LEVELS = np.array(model.QUANTILES)[OUTER]


def quantile_loss(limits, actual):
    error = actual[:, :, None] - limits
    return np.maximum(LEVELS * error, (LEVELS - 1) * error)


def daily_range(prices):
    """Volatility of each day from its open, high, low and close (Garman and Klass), and the change over night."""
    log = np.log(prices[["Open", "High", "Low", "Close"]])
    inside = 0.5 * (log.High - log.Low) ** 2 - (2 * np.log(2) - 1) * (log.Close - log.Open) ** 2
    return (inside.clip(lower=0) + (log.Open - log.Close.shift()) ** 2).clip(lower=1e-8)


class Market:
    def __init__(self, name, part):
        self.name, prices = name, data.load(name)
        self.days = data.days_of(prices, part)
        self.dates = prices.index[self.days]
        self.actual = data.targets(prices, self.days)
        change = np.log(prices.Close).diff()
        variance = daily_range(prices)
        past = np.log(np.stack([variance.rolling(n).mean().to_numpy() for n in (1, 5, 21, 63)], 1))
        self.past = np.column_stack([np.ones(len(past)), past])[self.days]
        ahead = np.stack([variance.rolling(n).mean().shift(-n).to_numpy() for n in range(1, model.HORIZON + 1)], 1)
        self.ahead = np.log(ahead)[self.days]
        root = np.sqrt(np.arange(1, model.HORIZON + 1))
        self.sizes = {"60 days": model.scale(prices).to_numpy()[self.days, None] * root,
                      "weighted": np.sqrt((change**2).ewm(alpha=0.06).mean().to_numpy())[self.days, None] * root}
        self.prices = prices


def fit(training):
    """The coefficients of the regression, and the factors that turn a volatility into the two limits."""
    x, y = np.concatenate([m.past for m in training]), np.concatenate([m.ahead for m in training])
    coefficients = np.linalg.lstsq(x, y, rcond=None)[0]
    add_regression(training, coefficients)
    factors = {}
    for name in training[0].sizes:
        ratio = np.concatenate([m.actual / m.sizes[name] for m in training])
        factors[name] = np.quantile(ratio, LEVELS, axis=0).T
    return coefficients, factors


def add_regression(markets, coefficients):
    for m in markets:
        m.sizes["regression"] = np.exp(0.5 * m.past @ coefficients) * np.sqrt(np.arange(1, model.HORIZON + 1))


def compare(markets, factors, seed=0):
    losses, inside, errors, unchanged = {}, {}, [], []
    for m in markets:
        network = model.forecast(m.prices, m.days)
        limits = {name: size[:, :, None] * factors[name] for name, size in m.sizes.items()}
        limits["network"] = network[:, :, OUTER]
        unit = m.sizes["60 days"][:, :1, None]  # so that calm and volatile markets count the same
        for name, value in limits.items():
            frame = pd.DataFrame(quantile_loss(value / unit, m.actual / unit[:, :, 0]).mean(2), index=m.dates)
            losses.setdefault(name, []).append(frame)
            inside.setdefault(name, []).append((m.actual >= value[:, :, 0]) & (m.actual <= value[:, :, 1]))
        errors.append(np.abs(m.actual - network[:, :, 1]) / unit[:, :, 0])
        unchanged.append(np.abs(m.actual) / unit[:, :, 0])
    result = {"markets": len(markets), "inside": {n: np.concatenate(v).mean(0).round(3).tolist() for n, v in inside.items()},
              "error_of_expected_price": round(float(np.concatenate(errors).mean() / np.concatenate(unchanged).mean() - 1), 4)}
    network = pd.concat(losses["network"]).groupby(level=0).mean().mean(axis=1)
    random = np.random.default_rng(seed)
    for name in limits:
        if name == "network":
            continue
        other = pd.concat(losses[name]).groupby(level=0).mean().mean(axis=1)
        difference = (network - other).to_numpy()
        # Blocks of 20 days, because forecasts for five days overlap and calm phases last
        starts = random.integers(0, len(difference) - 20, (2000, len(difference) // 20))
        draws = difference[(starts[:, :, None] + np.arange(20)).reshape(2000, -1)].mean(1) / other.mean()
        better = sum(a.to_numpy().mean() < b.to_numpy().mean() for a, b in zip(losses["network"], losses[name]))
        result[name] = {"change_of_loss": round(float(difference.mean() / other.mean()), 4),
                        "interval_95": np.quantile(draws, [0.025, 0.975]).round(4).tolist(), "better_in": int(better)}
    return result


if __name__ == "__main__":
    coefficients, factors = fit([Market(name, "training") for name in data.TRAINING])
    result = {}
    for label, names in {"training markets": data.TRAINING, "unseen markets": data.UNSEEN, "GLD": ["GLD"]}.items():
        markets = [Market(name, "test") for name in names]
        add_regression(markets, coefficients)
        result[label] = compare(markets, factors)
        print(label, json.dumps(result[label], indent=1))
    (data.FOLDER / "results.json").write_text(json.dumps(result, indent=1) + "\n")
