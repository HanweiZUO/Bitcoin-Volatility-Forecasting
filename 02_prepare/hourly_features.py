from pathlib import Path
import numpy as np
import pandas as pd

# Reading Data
root = Path(__file__).resolve().parents[1]
folder = root / "data/processed"
market = pd.read_parquet(folder / "btc_5m.parquet").set_index("decision_utc")
dvol = pd.read_csv(folder / "btc_dvol_hourly.csv", parse_dates=["bar_end_utc"])
assert market.index.to_series().diff().dropna().eq(pd.Timedelta(minutes=5)).all()

# Historical Volatility and Price Path
hour = 12  # Five-minute bars per hour
returns = 100 * np.log(market.close.mask(market.bad_price)).diff()
features = pd.DataFrame(index=market.index)
for hours in [1, 4, 12, 24]:
    features[f"rv_{hours}h"] = np.sqrt(returns.pow(2).rolling(hour * hours).sum())
features["return_1h"] = returns.rolling(hour).sum()
features["up_semivar"] = returns.clip(lower=0).pow(2).rolling(hour).sum()
features["down_semivar"] = returns.clip(upper=0).pow(2).rolling(hour).sum()
np.testing.assert_allclose(
    features.up_semivar + features.down_semivar, features.rv_1h.pow(2), atol=1e-10
)

# Trading Pressure
volume = market.volume.mask(market.bad_price)
total = volume.rolling(hour).sum()
buy = market.taker_buy_volume.rolling(hour).sum()
# Exclude the current hour from the 24-hour volume baseline.
previous = volume.shift(hour).rolling(24 * hour).sum() / 24
features["relative_volume"] = total / previous
features["imbalance"] = (2 * buy - total) / total

# Positioning
open_interest = market.sum_open_interest.where(market.sum_open_interest > 0)
features["oi_change"] = open_interest / open_interest.shift(hour) - 1
features["lsr_z"] = market.z

# Aligning DVOL
# Wait one extra hour after each DVOL bar closes.
features = features.loc[features.index.minute == 0].copy()
dvol = dvol.set_index("bar_end_utc")
features["dvol"] = dvol.close.mask(dvol.invalid).reindex(features.index).shift(1)
features["dvol_change"] = features.dvol.diff()

# Forecast Target
# Only the target uses the next hour. Leave gaps in place before shifting.
features["target"] = features.rv_1h.shift(-1)
features = features.replace([np.inf, -np.inf], np.nan)
features = features.loc[features.index.year <= 2025]

# Saving Data
features.to_parquet(folder / "hourly_features.parquet")
print(features.shape, "complete:", len(features.dropna()))
