"""Two attempts to improve the range of the live page, judged on 2023 and 2024 only. Neither helped, see README.md.

correction   The range becomes wider after a price outside it and narrower after a price inside. After each known
             outcome the logarithm of the width changes by STEP * (1 - 0.2) or by STEP * (0 - 0.2).
average      The mean of the limits of the network and of the regression.
"""

import numpy as np
import pandas as pd

import data
from data import model
from test import OUTER, Market, add_regression, fit, quantile_loss

STEPS = (0.01, 0.02, 0.04, 0.08)
WARM_UP = "2019-01-01"


def corrected(limits, middle, actual, step):
    """Limits with the correction. An outcome after h days is used from the day on which it is known."""
    width = np.ones(actual.shape)
    outside_after = np.where((actual > middle), (actual - middle) / (limits[:, :, 1] - middle),
                             (middle - actual) / (middle - limits[:, :, 0]))
    for h in range(model.HORIZON):
        size = 0.0
        for day in range(len(actual)):
            known = day - h - 1
            if known >= 0:
                size += step * ((outside_after[known, h] > width[known, h]) - 0.2)
            width[day, h] = np.exp(size)
    return middle[:, :, None] + (limits - middle[:, :, None]) * width[:, :, None]


def main():
    coefficients, factors = fit([Market(name, "training") for name in data.TRAINING])
    data.PARTS["with warm-up"] = (WARM_UP, data.PARTS["choice"][1])
    losses, inside = {}, {}
    for name in data.TRAINING:
        market = Market(name, "with warm-up")
        add_regression([market], coefficients)
        forecast = model.forecast(market.prices, market.days)
        network, middle = forecast[:, :, OUTER], forecast[:, :, 1]
        regression = market.sizes["regression"][:, :, None] * factors["regression"]
        limits = {"network": network, "regression": regression, "average": (network + regression) / 2}
        limits |= {f"correction, step {step}": corrected(network, middle, market.actual, step) for step in STEPS}
        judged = market.dates >= data.PARTS["choice"][0]
        unit = market.sizes["60 days"][:, :1, None]
        for label, value in limits.items():
            loss = quantile_loss(value / unit, market.actual / unit[:, :, 0])[judged].mean()
            hits = (market.actual >= value[:, :, 0]) & (market.actual <= value[:, :, 1])
            losses.setdefault(label, []).append(loss)
            inside.setdefault(label, []).append(hits[judged].mean())
    table = pd.DataFrame({"loss": {k: np.mean(v) for k, v in losses.items()},
                          "inside": {k: np.mean(v) for k, v in inside.items()},
                          "distance of a market from 80%": {k: np.abs(np.array(v) - 0.8).mean() for k, v in inside.items()}})
    table.insert(1, "change of the loss in %", (table.loss / table.loss["network"] - 1) * 100)
    print(table.round(4).to_string())


if __name__ == "__main__":
    main()
