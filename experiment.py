"""PDP with a support check: how often is each forced value plausible?"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor

SEED = 5


def partial_dependence(f, X, col, grid):
    out = []
    for v in grid:
        Z = X.copy()
        Z[:, col] = v
        out.append(f(Z).mean())
    return np.array(out)


def plausible_share(X, col, partner, value, tol=1.0):
    """Share of rows whose partner value is normal for rows that really have `value`."""
    near = np.abs(X[:, col] - value) < 0.5 * X[:, col].std()
    if near.sum() < 5:
        return 0.0
    mu, sd = X[near, partner].mean(), X[near, partner].std() + 1e-12
    return float(np.mean(np.abs(X[:, partner] - mu) < tol * 2 * sd))


def run():
    data = load_diabetes(as_frame=True)
    X = data.data.values
    model = RandomForestRegressor(300, min_samples_leaf=5, random_state=SEED).fit(X, data.target)
    cols = list(data.data.columns)
    a, b = cols.index("s1"), cols.index("s2")  # two strongly correlated blood measures
    grid = np.quantile(X[:, a], np.linspace(0.02, 0.98, 15))
    table = pd.DataFrame({
        "s1": grid,
        "mean_prediction": partial_dependence(model.predict, X, a, grid),
        "plausible_share": [plausible_share(X, a, b, v) for v in grid],
    })
    fig, (top, low) = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True)
    top.plot(table.s1, table.mean_prediction, color="#1f5fa8")
    top.set_ylabel("average prediction")
    low.bar(table.s1, table.plausible_share, width=np.ptp(grid) / 18, color="#a9a49a")
    low.set_ylabel("share plausible")
    low.set_xlabel("s1 (forced to this value for everyone)")
    return table, fig


if __name__ == "__main__":
    from report import save

    save(*run())
