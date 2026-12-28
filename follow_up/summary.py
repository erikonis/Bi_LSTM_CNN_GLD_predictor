"""Tables of the follow-up. Reads results/, prints them and writes results/summary.json."""

import json

import numpy as np

from common import RESULTS, TEST_YEARS, WINDOW, Dataset, diebold_mariano, metrics

# MAE, share of correct directions and Sharpe ratio of the submitted report (its log file).
REPORT = {
    2021: (0.6492, 0.54, 1.55), 2022: (0.8130, 0.55, 0.58), 2023: (0.6951, 0.49, -0.65),
    2024: (0.8737, 0.48, -0.85), 2025: (1.1071, 0.50, -0.96),
}


def load_runs(procedure, inputs):
    """{seed: forecast of all test days} of the repeated runs."""
    parts = {}
    for path in sorted(RESULTS.glob(f"runs-{procedure}-{inputs}-[0-9]*.npz")):
        for key, forecast in np.load(path).items():
            seed, year = key.split("|")
            parts.setdefault(int(seed), {})[int(year)] = forecast
    return {seed: np.concatenate([years[y] for y in TEST_YEARS]) for seed, years in parts.items()}


def main():
    data = Dataset()
    days = np.concatenate([data.fold(year)[2] for year in TEST_YEARS])
    actual, years = data.y[days], data.years[days]
    simple = np.load(RESULTS / "simple.npz")
    names = list(dict.fromkeys(key.split("|")[0] for key in simple))
    forecasts = {n: {0: np.concatenate([simple[f"{n}|{y}"] for y in TEST_YEARS])} for n in names}
    forecasts["Always up"] = {0: np.full(len(actual), 0.01)}
    networks = {
        "Network, as submitted": ("submitted", "all"),
        "Network, corrected": ("corrected", "all"),
        "Network, prices only": ("corrected", "price"),
        "Network, prices and indicators": ("corrected", "price+indicators"),
        "Network, prices and news": ("corrected", "price+news"),
        "Network, window of 10 days": ("corrected", "all-window10"),
        "Network, window of 20 days": ("corrected", "all-window20"),
    }
    for name, which in networks.items():
        runs = load_runs(*which)
        if runs:
            forecasts[name] = runs

    # Phases, known on the day of the forecast: volatility and trend of the last 30 days.
    close = data.frame["Log_Ret_Close"].to_numpy()
    window = np.stack([close[d - WINDOW + 1: d + 1] for d in data.days[days]])
    volatility, trend = window.std(axis=1), window.sum(axis=1)
    phases = {
        "calm": volatility <= np.median(volatility), "volatile": volatility > np.median(volatility),
        "rising": trend > 0, "falling": trend <= 0,
    }

    out = {"days": len(actual), "report": REPORT, "models": {}}
    zero = np.abs(actual)
    for name, runs in forecasts.items():
        rows = {y: [metrics(f[years == y], actual[years == y]) for f in runs.values()]
                for y in TEST_YEARS}
        total = np.array([np.abs(f - actual).mean() for f in runs.values()])
        tests = [diebold_mariano(f - actual, -actual) for f in runs.values()] \
            if name not in ("No change",) else []
        entry = {
            "runs": len(runs),
            "years": {y: {m: [float(np.mean([r[m] for r in rs])),
                              float(np.std([r[m] for r in rs], ddof=1)) if len(rs) > 1 else None]
                          for m in rs[0]} for y, rs in rows.items()},
            "mae": [float(total.mean()), float(total.std(ddof=1)) if len(runs) > 1 else None],
            "direction": float(np.mean([(np.sign(f) == np.sign(actual)).mean()
                                        for f in runs.values()])),
            "worse_than_no_change": sum(t[0] > 0 and t[1] < 0.05 for t in tests),
            "better_than_no_change": sum(t[0] < 0 and t[1] < 0.05 for t in tests),
            "phases": {p: float(np.mean([np.abs(f - actual)[mask].mean() for f in runs.values()])
                                / zero[mask].mean()) for p, mask in phases.items()},
        }
        out["models"][name] = entry
        spread = f" ± {entry['mae'][1]:.4f}" if entry["mae"][1] else ""
        print(f"\n{name} ({len(runs)} runs): MAE {entry['mae'][0]:.4f}{spread}, "
              f"direction {entry['direction']:.3f}, significantly worse / better than no change "
              f"in {entry['worse_than_no_change']} / {entry['better_than_no_change']}")
        print("  MAE      ", *(f"{entry['years'][y]['mae'][0]:.3f}" for y in TEST_YEARS))
        print("  direction", *(f"{entry['years'][y]['direction'][0]:.3f}" for y in TEST_YEARS))
        print("  Sharpe   ", *(f"{entry['years'][y]['sharpe'][0]:+.2f}"
                               + (f"±{entry['years'][y]['sharpe'][1]:.2f}"
                                  if entry["years"][y]["sharpe"][1] else "") for y in TEST_YEARS))
        print("  error relative to no change:",
              ", ".join(f"{p} {v:.3f}" for p, v in entry["phases"].items()))
    (RESULTS / "summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
