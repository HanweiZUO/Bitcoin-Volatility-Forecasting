from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone


# File Paths
folder = Path(__file__).resolve().parent
project = folder.parents[1]
source = project / "data/processed/hourly_features.parquet"

# Reading Data
# Fit the baseline on the same complete hours as the larger models.
data = pd.read_parquet(source).dropna()
assert data.index.is_unique and data.index.is_monotonic_increasing

# Feature Groups
base = ["rv_1h", "rv_4h", "rv_12h", "rv_24h"]
price = ["return_1h", "up_semivar", "down_semivar"]
flow = ["relative_volume", "imbalance"]
positions = ["oi_change", "lsr_z"]
options = ["dvol", "dvol_change"]
groups = {
    "HAR": base,
    "Full": base + price + flow + positions + options,
    "Price": base + price,
    "Flow": base + flow,
    "Positions": base + positions,
    "DVOL": base + options,
}


def train_year(name, estimator, year):
    # Parameter Setting
    # Reuse the best validation settings from this year's HAR model.
    path = folder.parent / "HAR/results" / name / "validation.csv"
    grid = pd.read_csv(path)
    grid = grid[grid.year == year]
    best_index = grid.validation_rmse.idxmin()
    best = grid.loc[[best_index]]
    parameters = best.drop(columns=["year", "validation_rmse"]).to_dict("records")[0]

    # Time Split
    cutoff = pd.Timestamp(f"{year-1}-10-01", tz="UTC")
    start = pd.Timestamp(f"{year}-01-01", tz="UTC")
    stop = pd.Timestamp(f"{year+1}-01-01", tz="UTC")
    end = data.index + pd.Timedelta(hours=1)
    train = data[end < cutoff]
    test = data[(data.index >= start) & (end < stop)]
    out = folder / "results" / name
    out.mkdir(parents=True, exist_ok=True)
    best.to_csv(out / f"settings_{year}.csv", index=False)

    # Model Training
    forecasts = test[["target"]].copy()
    for group, columns in groups.items():
        model = clone(estimator)
        model.set_params(**parameters)
        model.fit(train[columns], train.target)
        forecasts[group] = model.predict(test[columns]).clip(min=0)
        if group in ["HAR", "Full"]:
            joblib.dump(model, out / f"{group}_{year}.joblib")

    # Saving Predictions
    forecasts.to_parquet(out / f"{year}.parquet")
    print(name, year, len(train), len(test), flush=True)


# Annual Experiments
def run(name, estimator):
    for year in [2023, 2024, 2025]:
        train_year(name, estimator, year)
