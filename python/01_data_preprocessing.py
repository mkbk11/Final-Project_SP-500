"""Standalone source from 01_data_preprocessing.ipynb.
Notebook SHA256: 3240c7dfb70a2a77d398a2a43ae079d4e1cabfdfcbb0850284a9108cc4ce76e6
Run from any directory; outputs go to the SP500 project.
"""

import os as _sp500_os
from pathlib import Path as _Sp500Path
_sp500_os.environ.setdefault('MPLBACKEND', 'Agg')
_sp500_os.chdir(_Sp500Path(__file__).resolve().parents[1])

# %% [markdown] notebook cell 0
# # 01 Data Preprocessing
#
# Edited by Li Yanyi, Fang Yuyang
#
# Parse, check, clean, and split daily S&P 500 prices.

# %% [markdown] notebook cell 1
# ## 0. Function Definition and Basic Configuration

# %% notebook cell 2
import json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import exchange_calendars as xcals
from datetime import datetime
import numpy as np
from IPython.display import display

ROOT = Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
if not (ROOT / "run_sp500.py").is_file():
    raise FileNotFoundError("Start in the project root or its notebooks/ directory.")

# %% [markdown] notebook cell 3
# ### Path Config

# %% notebook cell 4
DATA_DIR = ROOT / "data"        # main directory

CLEAN_FILE = DATA_DIR / "processed" / "sp500_clean.csv"     # path of cleaned data

RAW_FILE = DATA_DIR / "raw" / "sp500_daily_1996-11-13_to_2026-11-12_raw.json"       # path of raw data

# %% [markdown] notebook cell 5
# ### Table, image and file saving

# %% notebook cell 6
def show_figure(fig, path):
    """save and display the charts of this stage."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    display(fig)
    plt.close(fig)

# %% [markdown] notebook cell 7
# ## 1. Parse raw data
#
# Read historical OHLC and volume from [Yahoo Finance](https://finance.yahoo.com/quote/%5EGSPC/history/).

# %% notebook cell 8
FIGURE_DIR = ROOT / "output" / "reruns" / "preprocessing"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# read raw file
path = RAW_FILE

with path.open(encoding="utf-8") as file:
    data = json.load(file)


# Extract timestamps and daily market trends, align them into a table by position
result = data["chart"]["result"][0]
quote = result["indicators"]["quote"][0]

df = pd.DataFrame({
    "timestamp": result["timestamp"],
    "open": quote["open"],
    "high": quote["high"],
    "low": quote["low"],
    "close": quote["close"],
    "volume": quote["volume"],
})

assert result["meta"]["symbol"] == "^GSPC"      # verify data

display(df.head())

# %% [markdown] notebook cell 9
# ## 2. Explore data
#
# Inspect missing values, descriptive statistics, and price distributions.

# %% notebook cell 10
market_cols = ["open", "high", "low", "close", "volume"]
market = df[market_cols]

# view basic infor
print(f"Sample size {len(df):,} | Total number of fields {df.shape[1]} | Number of market fields  {len(market_cols)}")
display(pd.DataFrame({"Field type": df.dtypes, "Missing quantity": df.isna().sum()}))

# descriptive statistics, using **sample variance** for variance
stats = market.describe(percentiles=[0.05, 0.25, 0.50, 0.75, 0.95]).T
stats["variance"] = market.var()
display(stats)

# draw histograms and boxplots for each field
fig, axes = plt.subplots(2, len(market_cols), figsize=(15, 5), layout="constrained")
for i, col in enumerate(market_cols):
    values = market[col].dropna()
    axes[0, i].hist(values, bins=30)
    axes[0, i].set_title(f"{col} histogram")
    axes[1, i].boxplot(values)
    axes[1, i].set_title(f"{col} boxplot")
    axes[1, i].set_xticks([])
show_figure(fig, FIGURE_DIR / "raw_distributions.png")

# calculate Pearson correlation coefficient and draw a heatmap
corr = market.corr()
fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
heatmap = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(market_cols)), market_cols, rotation=30)
ax.set_yticks(range(len(market_cols)), market_cols)
ax.set_title("Pearson correlation")
fig.colorbar(heatmap, ax=ax)
show_figure(fig, FIGURE_DIR / "raw_correlations.png")

display(df.loc[df["volume"].le(0), ["timestamp", "close", "volume"]])

# %% [markdown] notebook cell 11
# ## 3. Convert dates and types
#
# Use New York trading dates and normalize prices and volume.

# %% notebook cell 12
# Convert the Unix timestamps from UTC to New York time
df["date"] = (
    pd.to_datetime(df["timestamp"], unit="s", utc=True)  # UTC timestamps precede local trading-date conversion
    .dt.tz_convert("America/New_York")
    .dt.tz_localize(None)
    .dt.normalize()
)

# set the data types for price and trading volume
price_cols = ["open", "high", "low", "close"]
df[price_cols] = df[price_cols].astype("float64")
df["volume"] = df["volume"].astype("Int64")

df = df.sort_values("date", ignore_index=True)
df.head()

# %% [markdown] notebook cell 13
# ## 4. Check trading days
#
# Flag invalid prices and volume; compare dates with NYSE sessions.

# %% notebook cell 14
# check trading days
start, end = "1996-11-13", "2026-11-12"
nyse = xcals.get_calendar("XNYS", start=start, end=end)     # get the NYSE Trading Calendar
expected = nyse.sessions.tz_localize(None)
actual = pd.DatetimeIndex(df["date"].dropna().unique())

print("Expected trading days", len(expected))
print("Missing trading days", expected.difference(actual).strftime("%Y-%m-%d").tolist())
print("Unexpected dates", actual.difference(expected).strftime("%Y-%m-%d").tolist())

# check duplicate transaction dates
duplicates = df["date"].notna() & df["date"].duplicated(keep=False)
print("Records with duplicate dates", duplicates.sum())
assert not duplicates.any(), "Duplicate trading dates require review."
display(df.loc[duplicates])

# count missing values ​​in each field
display(df.isna().sum().rename("Number of missing values").to_frame())

# check if the price is less than or equal to 0 or infinite
prices = df[["open", "high", "low", "close"]]
bad_price = (prices.le(0) | prices.isin([float("inf"), -float("inf")])).any(axis=1)

# check whether the price is within the normal market range
bad_range = (
    df["low"].gt(df["high"])
    | df["open"].lt(df["low"]) | df["open"].gt(df["high"])
    | df["close"].lt(df["low"]) | df["close"].gt(df["high"])
)

# check if volume is less than or equal to 0
bad_volume = df["volume"].le(0).fillna(False)

print("Records with nonpositive or infinite prices", bad_price.sum())
print("Records with prices outside the valid range", bad_range.sum())
print("Records with volume less than or equal to 0", bad_volume.sum())
display(df.loc[bad_price | bad_range | bad_volume])
# do not delete real market extremes
assert not (bad_price | bad_range).any()
assert not prices.isna().any().any()

# %% [markdown] notebook cell 15
# Q1: **Why is it necessary to check trading days?**
#
# The stock market does not trade every day and is closed on weekends, holidays, and some special days. Therefore, it is not possible to directly use a regular calendar to determine whether data is missing, but rather to use the trading calendar of the stock exchange.
#
# Q2: **Why not just delete the outlier directly?**
#
# Financial markets may experience significant fluctuations due to economic crises, unexpected events, and other reasons, and these extreme values may be real and valuable data for research.

# %% [markdown] notebook cell 16
# ## 5. Clean and export
#
# Mark the verified zero volume as missing and check the saved CSV.

# %% notebook cell 17
df_clean = df.copy()        # copy original data

# mark the verified abnormal trading volume as missing
mask = df_clean["date"].eq(pd.Timestamp("2023-05-24")) & df_clean["volume"].eq(0)  # Only the verified zero-volume date is changed
df_clean.loc[mask, "volume"] = pd.NA
 
price_cols = ["open", "high", "low", "close"]
df_clean[price_cols] = df_clean[price_cols].round(3)        # 3 decimal places

# unified output location
CLEAN_FILE.parent.mkdir(parents=True, exist_ok=True)
df_clean = df_clean.sort_values("date").reset_index(drop=True)
df_clean.to_csv(CLEAN_FILE, index=False, float_format="%.3f", date_format="%Y-%m-%d")
saved = pd.read_csv(CLEAN_FILE, parse_dates=["date"], dtype={"volume": "Int64"})
pd.testing.assert_frame_equal(saved, df_clean, check_dtype=False)
assert len(saved) == 7547
assert saved.loc[saved["volume"].isna(), "date"].tolist() == [pd.Timestamp("2023-05-24")]
display(saved.head())
print(f"Validation passed: {len(saved):,} records, {saved['volume'].isna().sum()} missing volume values.")

# %% [markdown] notebook cell 18
# ## 6. Split by date
#
# Save chronological 8:1:1 EDA splits; training excludes targets crossing boundaries.

# %% notebook cell 19
split_dir = ROOT / "data" / "splits"
split_dir.mkdir(parents=True, exist_ok=True)

# sort by transaction date and then split in chronological order
data = df_clean.sort_values("date").reset_index(drop=True)  # chronological ordering prevents random mixing

# set dataset partitioning location
n = len(data)
train_end = int(n * 0.8)
val_end = int(n * 0.9)

# split the dataset chronologically
splits = {
    "train": data.iloc[:train_end],
    "val": data.iloc[train_end:val_end],
    "test": data.iloc[val_end:],
}

# confirm that all records have been assigned and that the date ranges of each set do not overlap
assert sum(len(part) for part in splits.values()) == len(data)
assert splits["train"]["date"].max() < splits["val"]["date"].min()
assert splits["val"]["date"].max() < splits["test"]["date"].min()

for name, part in splits.items():
    file = split_dir / f"sp500_{name}.csv"
    part.to_csv(file, index=False, float_format="%.3f", date_format="%Y-%m-%d")

    start, end = part["date"].iloc[[0, -1]].dt.strftime("%Y-%m-%d")
    print(f"{file.name}  {len(part):,} rows  {start} to {end}")

