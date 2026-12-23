import sys
import numpy as np
import pandas as pd
from dataset import ROOT, OUT, YEARS

# Plotting Setup
sys.path.append(str(ROOT.parents[1] / ".deps"))
import matplotlib.pyplot as plt


# Reading Predictions
parts = []
for year in YEARS:
    data = pd.read_parquet(OUT / "Ridge" / f"{year}.parquet")
    # Compare forecasts only when both the timestamp and target match.
    for name in ["SVR", "RandomForest", "XGBoost", "LinearSVR"]:
        path = OUT / name / f"{year}.parquet"
        predictions = pd.read_parquet(path)
        assert predictions.target.equals(data.target)
        data[name] = predictions[name]
    parts.append(data)

full = pd.concat(parts)
assert full.index.is_unique and np.isfinite(full).all().all()
full.to_csv(OUT / "predictions.csv")


# Model Evaluation
errors = full.drop(columns="target").sub(full.target, axis=0)
scores = []
for year in YEARS + ["All"]:
    sample = errors if year == "All" else errors[errors.index.year == year]
    for name in sample.columns:
        mae = sample[name].abs().mean()
        rmse = np.sqrt(sample[name].pow(2).mean())
        scores.append([year, name, len(sample), mae, rmse])

table = pd.DataFrame(scores, columns=["year", "model", "n", "MAE", "RMSE"])
table.to_csv(OUT / "scores.csv", index=False)
print(table.to_string(index=False))


# Paired Bootstrap
# Sample weeks together so neighbouring hourly errors stay in the same block.
rng = np.random.default_rng(42)
intervals = []
for model in ["SVR", "RandomForest", "XGBoost", "LinearSVR"]:
    baseline = "Ridge"
    delta = errors[baseline].abs() - errors[model].abs()
    totals = delta.resample("7D").agg(["sum", "count"])
    ids = rng.integers(len(totals), size=(3000, len(totals)))
    samples = totals["sum"].values[ids].sum(axis=1) / totals["count"].values[ids].sum(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    intervals.append([baseline, model, delta.mean(), low, high])

bounds = pd.DataFrame(intervals, columns=["baseline", "model", "MAE_gain", "low", "high"])
bounds.to_csv(OUT / "intervals.csv", index=False)
print(bounds)


# Plotting
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
annual = table[table.year != "All"]
for axis, metric in zip(axes, ["MAE", "RMSE"]):
    values = annual.pivot(index="year", columns="model", values=metric)
    values.plot.bar(ax=axis, rot=0, title=metric, ylabel="Volatility percentage points")
plt.tight_layout()
plt.savefig(OUT / "comparison.png")
