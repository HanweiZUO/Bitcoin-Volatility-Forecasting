import numpy as np
import pandas as pd
from dataset import OUT, YEARS, read_data, split


# Reading Data
folder = OUT / "kernel_comparison"
folder.mkdir(exist_ok=True)
frame = read_data()
parts = []
settings = []
for year in YEARS:
    train, valid, test = split(frame, year)
    data = test[["target", "rv_60m"]].copy()

    # Volatility Groups
    # Use training cutoffs so test observations cannot change the groups.
    limits = train.rv_60m.quantile([0.2, 0.4, 0.6, 0.8]).tolist()
    data["group"] = pd.cut(data.rv_60m, [-np.inf] + limits + [np.inf], labels=False) + 1

    # Reading Predictions
    for name in ["Ridge", "LinearSVR", "SVR"]:
        pred = pd.read_parquet(OUT / name / f"{year}.parquet")
        assert pred.target.equals(data.target)
        data[name] = pred[name]
        if name != "Ridge":
            grid = pd.read_csv(OUT / name / "validation.csv")
            grid = grid[grid.year == year]
            best = grid.loc[grid.validation_rmse.idxmin()]
            settings.append([year, name, best.svr__C, best.svr__epsilon])
    parts.append(data)

# Saving Selected Parameters
full = pd.concat(parts).rename(columns={"SVR": "RBF"})
params = pd.DataFrame(settings, columns=["year", "model", "C", "epsilon"])
params.to_csv(folder / "settings.csv", index=False)
print(params)


# Model Evaluation
def compare(rows):
    result = {"n": len(rows), "actual": rows.target.mean()}
    for name in ["Ridge", "LinearSVR", "RBF"]:
        error = rows[name] - rows.target
        result[name + "_bias"] = error.mean()
        result[name + "_mae"] = error.abs().mean()
        result[name + "_rmse"] = np.sqrt(error.pow(2).mean())
    return result


scores = {"All": compare(full)}
for year, rows in full.groupby(full.index.year):
    scores[year] = compare(rows)
for group, rows in full.groupby("group"):
    scores[f"Q{group}"] = compare(rows)

table = pd.DataFrame(scores).T
table.to_csv(folder / "scores.csv")
print(table.round(6).to_string())

# Paired Weekly Bootstrap
# Draw the same weeks for both models. Positive differences favour RBF.
rng = np.random.default_rng(42)
loss = full[["LinearSVR", "RBF"]].sub(full.target, axis=0).abs()
blocks = loss.resample("7D").sum()
counts = loss.resample("7D").size().values
ids = rng.integers(len(blocks), size=(3000, len(blocks)))
n = counts[ids].sum(axis=1)
delta = (blocks.LinearSVR - blocks.RBF).values
samples = delta[ids].sum(axis=1) / n
print("95% MAE gain interval", np.quantile(samples, [0.025, 0.975]))
