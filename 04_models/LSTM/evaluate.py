import numpy as np
import pandas as pd
from dataset import OUT, YEARS, read_data, split

# Reading Predictions
data = read_data()
parts = []
for year in YEARS:
    test = split(data, year)[2]
    predictions = pd.read_parquet(OUT / "attention" / f"attention_{year}.parquet")
    weights = pd.read_parquet(OUT / "attention" / f"weights_{year}.parquet")
    # Each row of weights describes the same 96 steps as its forecast.
    assert predictions.target.equals(test.target)
    assert weights.index.equals(test.index)
    np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-6)
    parts.append(predictions)

# Model Evaluation
full = pd.concat(parts)
full.to_csv(OUT / "predictions.csv")
rows = []
for year in YEARS + ["All"]:
    sample = full if year == "All" else full[full.index.year == year]
    errors = sample.attention - sample.target
    rows.append([year, len(sample), errors.abs().mean(), np.sqrt(errors.pow(2).mean())])

# Saving Results
scores = pd.DataFrame(rows, columns=["year", "n", "MAE", "RMSE"])
scores.to_csv(OUT / "scores.csv", index=False)
print(scores)
