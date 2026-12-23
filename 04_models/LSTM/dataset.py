from pathlib import Path
import numpy as np
import pandas as pd

# File Paths
ROOT = Path(__file__).resolve().parent
project = ROOT.parents[1]
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

# Parameter Setting
YEARS = [2023, 2024, 2025]
WINDOWS = [4, 16, 48, 96]  # 1, 4, 12 and 24 hours
FEATURES = ['rv_60m', 'rv_240m', 'rv_720m', 'rv_1440m']


def read_data():
    # Reading Data
    data = pd.read_parquet(project / "data/processed/btc_5m.parquet")
    data = data.set_index("decision_utc").sort_index()
    price = data["close"].mask(data["bad_price"])
    squared = (100 * np.log(price).diff()).pow(2)

    # Building HAR Features
    # Require all three five-minute returns in each 15-minute block.
    blocks = squared.resample("15min", closed="right", label="right").sum(min_count=3)
    hourly = blocks.index[blocks.index.minute == 0]
    frame = pd.DataFrame(index=hourly)
    for count in WINDOWS:
        frame[f"rv_{count * 15}m"] = np.sqrt(blocks.rolling(count).sum())

    # Oldest to newest, ending at the forecast origin.
    sequence = {}
    for lag in range(95, -1, -1):
        sequence[f"lag_{lag}"] = np.sqrt(blocks.shift(lag).reindex(hourly))
    frame = frame.join(pd.DataFrame(sequence))
    # Forecast Target
    frame["target"] = frame["rv_60m"].shift(-1)
    frame = frame.dropna()
    assert np.allclose(frame["target"], data.loc[frame.index, "future"])
    return frame


# Training, Validation and Test Periods
def split(frame, year):
    # Reserve the last three months before each test year for validation.
    validation = pd.Timestamp(f"{year-1}-10-01", tz="UTC")
    start = pd.Timestamp(f"{year}-01-01", tz="UTC")
    stop = pd.Timestamp(f"{year+1}-01-01", tz="UTC")
    # Keep the full forecast hour inside its own period.
    end = frame.index + pd.Timedelta(hours=1)
    train = frame[end < validation]
    valid = frame[(frame.index >= validation) & (end < start)]
    test = frame[(frame.index >= start) & (end < stop)]
    return train, valid, test
