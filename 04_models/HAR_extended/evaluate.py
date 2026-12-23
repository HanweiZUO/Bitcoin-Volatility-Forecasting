from pathlib import Path
import sys
import numpy as np
import pandas as pd

# File Paths
folder = Path(__file__).resolve().parent
project = folder.parents[1]
sys.path.append(str(project / ".deps"))
import matplotlib.pyplot as plt


# Reading Predictions
out = folder / "results"
models = ["Ridge", "LinearSVR", "SVR", "RandomForest", "XGBoost"]
groups = ["HAR", "Price", "Flow", "Positions", "DVOL", "Full"]
baseline = folder.parent / "HAR/results/predictions.csv"
reference = pd.read_csv(baseline, index_col=0, parse_dates=True)
features = pd.read_parquet(project / "data/processed/hourly_features.parquet")
# Keep only test hours with all 13 features available.
common = reference.index.intersection(features.dropna().index)
rows = []
intervals = []
rng = np.random.default_rng(42)

for model in models:
    parts = []
    for year in [2023, 2024, 2025]:
        parts.append(pd.read_parquet(out / model / f"{year}.parquet"))
    forecasts = pd.concat(parts)
    assert forecasts.index.equals(common)
    assert np.isfinite(forecasts).all().all()
    np.testing.assert_allclose(forecasts.target, reference.loc[common, "target"])

    # Model Evaluation
    errors = forecasts[groups].sub(forecasts.target, axis=0)
    for year in [2023, 2024, 2025, "All"]:
        sample = errors if year == "All" else errors[errors.index.year == year]
        mae = sample.abs().mean()
        rmse = np.sqrt(sample.pow(2).mean())
        for group in groups:
            rows.append({
                "year": year, "model": model, "features": group, "n": len(sample),
                "MAE": mae[group], "RMSE": rmse[group],
                "MAE_gain_pct": 100 * (1 - mae[group] / mae["HAR"]),
                "RMSE_gain_pct": 100 * (1 - rmse[group] / rmse["HAR"]),
            })

    # Paired Weekly Bootstrap
    # A positive gain means the added features lowered absolute error.
    gains = pd.DataFrame(index=errors.index)
    for group in groups[1:]:
        gains[group] = errors.HAR.abs() - errors[group].abs()
    weeks = gains.resample("7D").sum()
    counts = gains.resample("7D").size().values
    ids = rng.integers(len(weeks), size=(3000, len(weeks)))
    for group in groups[1:]:
        samples = weeks[group].values[ids].sum(axis=1) / counts[ids].sum(axis=1)
        low, high = np.quantile(samples, [0.025, 0.975])
        intervals.append([model, group, gains[group].mean(), low, high])


# Saving Results
scores = pd.DataFrame(rows)
scores.to_csv(out / "scores.csv", index=False)
bounds = pd.DataFrame(intervals, columns=["model", "features", "MAE_gain", "low", "high"])
bounds.to_csv(out / "intervals.csv", index=False)
all_years = scores[scores.year == "All"]
print(all_years.round(5).to_string(index=False))
print(bounds[bounds.features == "Full"])

# Plotting
fig, axes = plt.subplots(2, 1, figsize=(10, 8))
for axis, metric in zip(axes, ["MAE_gain_pct", "RMSE_gain_pct"]):
    values = all_years.pivot(index="model", columns="features", values=metric)
    values.loc[models, groups[1:]].plot.bar(ax=axis, rot=0)
    axis.axhline(0, linewidth=1)
    axis.set_ylabel(metric.split("_")[0] + " reduction (%)")
    axis.set_xlabel("")
    axis.legend(ncol=5)
fig.suptitle("Error reduction relative to matched HAR (2023-2025)")
plt.tight_layout()
plt.savefig(out / "comparison.png")
