from pathlib import Path
import numpy as np
import pandas as pd


# File Paths
root = Path(__file__).resolve().parents[1]
raw = root / "01_raw_data/binance_5m"
output = root / "data/processed"
tables = root / "03_eda/tables"
output.mkdir(parents=True, exist_ok=True)
tables.mkdir(parents=True, exist_ok=True)

# Five-Minute Grid
grid = pd.date_range(
    "2021-01-01",
    "2026-01-01",
    freq="5min",
    inclusive="left",
    tz="UTC",
    name="open_time",
)
audit = []


# Reading Prices
columns = [
    "start",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "end",
    "quote_volume",
    "trades",
    "taker_buy_volume",
    "taker_buy_quote",
    "ignore",
]
price_files = sorted(raw.glob("BTCUSDT-5m-*.zip"))
assert len(price_files) == 60
months = []
for file in price_files:
    # Older files do not have a header.
    first = pd.read_csv(file, header=None, nrows=1)
    skip = 0 if str(first.iloc[0, 0]).isdigit() else 1
    prices = pd.read_csv(file, names=columns, skiprows=skip)
    assert (prices["end"] - prices["start"] == 299999).all()
    prices.index = pd.to_datetime(prices["start"], unit="ms", utc=True)
    months.append(prices.drop(columns=["start", "end", "ignore"]))


# Reading Futures Metrics
metric_files = sorted(raw.glob("BTCUSDT-metrics-*.zip"))
assert len(metric_files) == 1826
days = []
for file in metric_files:
    metrics = pd.read_csv(file)
    assert metrics["symbol"].eq("BTCUSDT").all()
    metrics.index = pd.to_datetime(metrics["create_time"], utc=True)
    days.append(metrics.drop(columns=["create_time", "symbol"]))


# Checking Timestamps
def align(parts, source):
    rows = pd.concat(parts).sort_index()
    duplicates = rows[rows.index.duplicated(keep=False)]
    counts = duplicates.groupby(level=0).nunique(dropna=False)
    conflicts = counts.index[counts.max(axis=1) > 1]
    audit.append(
        {
            "source": source,
            "rows": len(rows),
            "extra_duplicates": rows.index.duplicated().sum(),
            "conflicting_times": len(conflicts),
            "off_grid": (~rows.index.isin(grid)).sum(),
            "missing_times": len(grid.difference(rows.index)),
        }
    )
    # Keep one identical copy. Leave conflicting observations and gaps empty.
    unique = rows[~rows.index.duplicated()]
    return unique.drop(index=conflicts).reindex(grid)


prices = align(months, "5m")
metrics = align(days, "metrics")
data = prices.join(metrics)
pd.DataFrame(audit).to_csv(tables / "quality.csv", index=False)
data.describe(percentiles=[0.01, 0.5, 0.99]).T.to_csv(tables / "fields.csv")


# Checking Prices
bad_low = prices.low > prices[["open", "close"]].min(axis=1)
bad_high = prices.high < prices[["open", "close"]].max(axis=1)
data["bad_price"] = (
    (prices.low <= 0) | bad_low | bad_high | (prices.volume <= 0) | prices.close.isna()
)


# Long/Short Ratio
ratio = metrics["count_long_short_ratio"]
data["lsr"] = ratio.where((ratio > 0) & np.isfinite(ratio))
log_ratio = np.log(data["lsr"])
# Use the previous seven days (2,016 bars), allowing up to 20 missing bars.
history = log_ratio.shift(1).rolling(2016, min_periods=1996)
data["z"] = (log_ratio - history.mean()) / history.std().replace(0, np.nan)
data["abs_z"] = data["z"].abs()


# Hourly Volatility
price = prices.close.mask(data.bad_price)
returns = np.log(price).diff()
data["past"] = 100 * np.sqrt(returns.pow(2).rolling(12).sum())
data["future"] = data["past"].shift(-12)
# Binance timestamps mark the start of each bar. Use it only after it closes.
data["decision_utc"] = grid + pd.Timedelta(minutes=5)


# Saving Data
data.to_parquet(output / "btc_5m.parquet")
print("Five-minute rows:", len(data))
