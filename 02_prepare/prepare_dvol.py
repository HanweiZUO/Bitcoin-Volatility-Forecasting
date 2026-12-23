from pathlib import Path
import json
import pandas as pd

# File Paths
root = Path(__file__).resolve().parents[1]
folder = root / "01_raw_data/deribit_dvol"
output = root / "data/processed"
output.mkdir(parents=True, exist_ok=True)

# Reading Monthly Files
rows = []
for month in pd.date_range("2021-01-01", "2025-12-01", freq="MS"):
    path = folder / f"{month:%Y-%m}.json"
    response = json.loads(path.read_text(encoding="utf8"))
    assert response["testnet"] is False
    assert response["result"]["continuation"] is None
    rows.extend(response["result"]["data"])

# Data Quality
d = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close"])
d.index = pd.to_datetime(d.pop("time"), unit="ms", utc=True)
d.index.name = "bar_start_utc"
d = d.sort_index()
grid = pd.date_range("2021-01-01", "2026-01-01", freq="h", inclusive="left", tz="UTC")
assert d.index.is_unique and d.index.isin(grid).all()
low_error = d.low > d[["open", "close"]].min(axis=1)
high_error = d.high < d[["open", "close"]].max(axis=1)
d["invalid"] = low_error | high_error | (d.low <= 0) | d.isna().any(axis=1)

# Saving Data
# The source timestamp marks the open. The close is known one hour later.
d["bar_end_utc"] = d.index + pd.Timedelta(hours=1)
d.to_csv(output / "btc_dvol_hourly.csv")
print(len(d), "invalid:", d.invalid.sum())
