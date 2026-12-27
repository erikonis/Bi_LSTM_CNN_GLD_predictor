"""Simple forecasts on the folds of the report. Writes results/simple.json and .npz."""

import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import RESULTS, TEST_YEARS, Dataset, metrics

SEEDS = 10


def ridge(x, y, train, val, test):
    """Ridge regression, with the strength of the penalty chosen on the validation year."""
    models = [make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(x[train], y[train])
              for a in 10.0 ** np.arange(0, 7)]
    best = min(models, key=lambda m: np.abs(m.predict(x[val]) - y[val]).mean())
    return best.predict(x[test])


def boosting(x, y, train, val, test):
    """Gradient boosted trees; the number of trees is chosen on the validation year."""
    forecasts = []
    for seed in range(SEEDS):
        model = HistGradientBoostingRegressor(
            learning_rate=0.03, max_iter=200, max_leaf_nodes=8, min_samples_leaf=40,
            max_features=0.5, early_stopping=False, random_state=seed)
        model.fit(x[train], y[train])
        errors = [np.abs(p - y[val]).mean() for p in model.staged_predict(x[val])]
        steps = list(model.staged_predict(x[test]))
        forecasts.append(steps[int(np.argmin(errors))])
    return np.mean(forecasts, axis=0)


def main():
    data = Dataset()
    y = data.y
    last_day = data.x[:, -1]
    window = data.x.reshape(len(data.x), -1)
    today = data.x[:, -1, data.inputs.index("Log_Ret_Close")]

    forecasts = {
        "No change": lambda tr, va, te: np.zeros(len(te)),
        "Mean of the past": lambda tr, va, te: np.full(len(te), y[np.r_[tr, va]].mean()),
        "Same as today": lambda tr, va, te: today[te],
        "Ridge, last day": lambda tr, va, te: ridge(last_day, y, tr, va, te),
        "Ridge, 30 days": lambda tr, va, te: ridge(window, y, tr, va, te),
        "Boosting, last day": lambda tr, va, te: boosting(last_day, y, tr, va, te),
    }
    table, saved = {}, {}
    for name, forecast in forecasts.items():
        table[name] = {}
        for year in TEST_YEARS:
            train, val, test = data.fold(year)
            predicted = forecast(train, val, test)
            saved[f"{name}|{year}"] = predicted
            table[name][year] = metrics(predicted, y[test])
        print(name, [f"{table[name][k]['mae']:.3f}/{table[name][k]['direction']:.3f}/"
                     f"{table[name][k]['sharpe']:.2f}" for k in TEST_YEARS], flush=True)
    np.savez_compressed(RESULTS / "simple.npz", **saved)
    (RESULTS / "simple.json").write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
