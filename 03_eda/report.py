from pathlib import Path
import base64
import json
import sys
import pandas as pd


# File Paths
here = Path(__file__).resolve().parent
sys.path.append(str(here.parent / ".deps"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Reading Data
notes = json.loads((here / "report_notes.json").read_text(encoding="utf8"))
folder = here.parent / "data/processed"
features = pd.read_parquet(folder / "hourly_features.parquet")
iv = pd.read_csv(folder / "btc_dvol_hourly.csv", parse_dates=["bar_start_utc"])
raw = pd.read_parquet(folder / "btc_5m.parquet")
sample = features.dropna()
figures = here / "figures"
tables = here / "tables"
figures.mkdir(exist_ok=True)
tables.mkdir(exist_ok=True)

# Report Layout
html = [
    '<!doctype html><html lang="en"><meta charset="utf-8"><title>BTCUSDT volatility | Exploratory data analysis</title><body style="max-width:1020px;margin:auto;font-family:sans-serif;line-height:1.55">',
    "<h1>BTCUSDT perpetual futures and Bitcoin implied volatility</h1>",
    '2021-2025 | Hourly observations in UTC | 13 features for forecasting realized volatility over the next hour.',
]


# Saving Tables and Figures
def table(name, data):
    data.to_csv(tables / (name + ".csv"))
    html.append(data.round(4).to_html())


def save(name):
    path = figures / (name + ".png")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    html.append(
        '<img width="100%" src="data:image/png;base64,'
        + base64.b64encode(path.read_bytes()).decode()
        + '">'
    )


# Coverage
html.append(
    notes["coverage"].format(price_count=len(raw), zero_count=raw.volume.eq(0).sum())
)
html.append(pd.read_csv(tables / "quality.csv").to_html(index=False))
table("binance_all", raw.select_dtypes(include="number").describe().T)
iv = iv.set_index("bar_start_utc").sort_index()
missing = len(
    pd.date_range(iv.index.min(), iv.index.max(), freq="h").difference(iv.index)
)
html.append(
    notes["options"].format(
        iv_count=len(iv),
        start=iv.index.min(),
        end=iv.index.max(),
        missing=missing,
        invalid=iv.invalid.sum(),
    )
)
table("dvol_summary", iv[["open", "high", "low", "close"]].describe().T)

# Hourly Features
html.append(notes["features"].format(row_count=len(features), complete=len(sample)))
summary = features.describe(percentiles=[0.01, 0.5, 0.99]).T
summary["missing"] = features.isna().sum()
table("hourly_summary", summary)
table(
    "annual_coverage",
    pd.DataFrame(
        {
            "rows": features.groupby(features.index.year).size(),
            "complete": sample.groupby(sample.index.year).size(),
        }
    ),
)
fig, axes = plt.subplots(5, 3, figsize=(12, 13))
for col, axis in zip(features.columns, axes.flat):
    axis.hist(features[col].dropna(), bins=60, log=True)
    axis.set_title(col)
axes.flat[-1].set_visible(False)
fig.suptitle("Hourly distributions (log count)")
save("08_features")

# Daily Volatility
html.append(notes["daily"])
fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
for axis, key, label in zip(
    axes, ["dvol", "target"], ["DVOL (annual %)", "Next hour RV (%)"]
):
    values = features[key].resample("D").median()
    axis.plot(values.index, values)
    axis.set_ylabel(label)
save("09_dvol_rv")

# Rank Correlations
html.append(notes["correlations"])
corr = pd.DataFrame({"all": sample.corr(method="spearman").target})
for year, rows in sample.groupby(sample.index.year):
    corr[str(year)] = rows.corr(method="spearman").target
table("hourly_correlations", corr.drop(index="target"))
corr["all"].drop("target").sort_values().plot.barh(
    figsize=(10, 5), xlabel="Spearman correlation with next hour RV"
)
save("10_rank")

# DVOL Groups
bins = pd.qcut(sample.dvol, 5, labels=False) + 1
table(
    "dvol_groups",
    sample.groupby(bins).agg(
        n=("target", "size"),
        mean_dvol=("dvol", "mean"),
        past_rv=("rv_1h", "mean"),
        future_rv=("target", "mean"),
    ),
)

# Saving the Report
html.append(notes["limitations"])
(here / "EDA.html").write_text("\n".join(html) + "</body>", encoding="utf8")
