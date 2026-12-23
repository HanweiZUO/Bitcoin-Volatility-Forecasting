import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid
from dataset import FEATURES, OUT, YEARS, split


def run_experiment(name, frame, estimator, grid):
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    records = []

    for year in YEARS:
        # Time Split
        train, valid, test = split(frame, year)
        best_error = np.inf

        # Model Training
        # Pick parameters on the previous quarter, never on the test year.
        for setting in ParameterGrid(grid):
            model = clone(estimator)
            model.set_params(**setting)
            model.fit(train[FEATURES], train.target)
            pred = model.predict(valid[FEATURES]).clip(min=0)
            error = np.sqrt(((pred - valid.target) ** 2).mean())
            records.append({"year": year, "validation_rmse": error, **setting})
            if error < best_error:
                best_error = error
                best_model = model

        # Model Evaluation
        result = test[["target"]].copy()
        result[name] = best_model.predict(test[FEATURES]).clip(min=0)
        print(name, year, "MAE", (result.target - result[name]).abs().mean(), flush=True)

        # Saving Results
        result.to_parquet(folder / f"{year}.parquet")
        joblib.dump(best_model, folder / f"{year}.joblib")

    pd.DataFrame(records).to_csv(folder / "validation.csv", index=False)
