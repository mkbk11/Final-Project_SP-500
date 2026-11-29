"""Read project assets without importing executable research scripts.

Only deterministic feature/label/split transformations are repeated here.
Saved model scores and experiments are read verbatim; no model is fitted.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

WEB = Path(__file__).resolve().parents[1]
ROOT = WEB.parent
REPOSITORY = "https://github.com/mkbk11/Final-Project_SP-500"
ORIGINAL = ["return_1d", "return_5d", "return_20d", "volatility_20d", "intraday_return", "intraday_range"]
MARKET = ["vix_close", "vix_change", "treasury_2y_change_bp", "dxy_change_pct", "wti_change_usd"]
MODEL_SPECS = {
    "class_a": {"label": "XGBoost · Class A", "kind": "probability", "task": "classification", "threshold": 0.4277630448341369},
    "class_b": {"label": "XGBoost · Class B", "kind": "probability", "task": "classification", "threshold": 0.4087408185005188},
    "xgb_reg": {"label": "XGBoost · Regression", "kind": "return", "task": "regression", "threshold": 0.002},
    "ridge": {"label": "Ridge", "kind": "return", "task": "regression", "threshold": 0.002},
    "mlp": {"label": "MLP", "kind": "return", "task": "regression", "threshold": 0.002},
    "ddqn": {"label": "DDQN · Saved policy replay", "kind": "position", "task": "regression", "threshold": None},
}


def manifest():
    return json.loads((WEB / "data/manifest.json").read_text(encoding="utf-8"))


def source_digest(path):
    """Hash source bytes with Git's LF form for text, exact bytes for images.

    Windows checkouts may turn committed LF into CRLF without changing the
    research values. Every other byte still participates in the fingerprint.
    """
    content = Path(path).read_bytes()
    if Path(path).suffix.lower() in {".csv", ".json"}:
        content = content.replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()


def asset_path(key):
    return ROOT / manifest()["assets"][key]["path"]


def source_url(key):
    snapshot = manifest()
    return f"{REPOSITORY}/blob/{snapshot['source_commit']}/{snapshot['assets'][key]['path']}"


@st.cache_data(show_spinner=False)
def _csv(path, stamp):
    return pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip")


def table(key):
    path = asset_path(key)
    f = _csv(str(path), path.stat().st_mtime_ns)
    # Saved runs predate English notebook translations. Translate display labels,
    # not metric values or original files.
    if "method" in f:
        f["method"] = f["method"].replace({"时序": "Chronological", "随机": "Random"})
    return f


@st.cache_data(show_spinner=False)
def _prices(path, stamp):
    chart = json.loads(Path(path).read_text())["chart"]["result"][0]
    q = chart["indicators"]["quote"][0]
    dates = pd.to_datetime(chart["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
    f = pd.DataFrame({c: q[c] for c in ["open", "high", "low", "close", "volume"]}, index=dates).sort_index()
    f.index.name = "signal_date"
    f[["open", "high", "low", "close"]] = f[["open", "high", "low", "close"]].round(3)
    f.loc[f.volume <= 0, "volume"] = np.nan
    if f.index.duplicated().any() or not np.isfinite(f[["open", "high", "low", "close"]]).all().all():
        raise ValueError("Invalid source prices or duplicate dates.")
    return f


def prices():
    p = asset_path("raw_prices")
    return _prices(str(p), p.stat().st_mtime_ns)


@st.cache_data(show_spinner=False)
def features(bars):
    """Notebook 02 feature definitions; historical windows only."""
    c, o, h, low, v = (bars[n] for n in ["close", "open", "high", "low", "volume"])
    f = pd.DataFrame(index=bars.index)
    for n in [1, 5, 20]:
        f[f"return_{n}d"] = c.pct_change(n, fill_method=None)
    f["volatility_20d"] = f.return_1d.rolling(20).std(ddof=1)
    f["intraday_return"], f["intraday_range"] = c / o - 1, (h - low) / o
    f["close_vs_sma20"] = c / c.rolling(20).mean() - 1
    f["sma5_vs_sma20"] = c.rolling(5).mean() / c.rolling(20).mean() - 1
    f["overnight_return"] = o / c.shift(1) - 1
    f["close_location"] = (c - low) / (h - low).replace(0, np.nan)
    f["volatility_5d"] = f.return_1d.rolling(5).std(ddof=1)
    f["avg_intraday_range_20d"] = f.intraday_range.rolling(20).mean()
    f["volume_change_1d"] = v.pct_change(fill_method=None)
    f["volume_vs_prev20"] = v / v.shift(1).rolling(20).mean() - 1
    return f.replace([np.inf, -np.inf], np.nan)


@st.cache_data(show_spinner=False)
def intervals(bars):
    dates = bars.index.to_series()
    f = pd.DataFrame({"signal_date": dates, "trade_date": dates.shift(-1), "settle_date": dates.shift(-2),
                      "entry_open": bars.open.shift(-1), "exit_open": bars.open.shift(-2)})
    f = f.dropna().reset_index(drop=True)
    f["target_return"] = f.exit_open / f.entry_open - 1
    entry = np.rint(f.entry_open * 1000).astype(np.int64)
    exit_ = np.rint(f.exit_open * 1000).astype(np.int64)
    # Strict >0.002 using integer milliprices, as in Notebook 02.
    f["target_class"] = ((exit_ - entry) * 500 > entry).astype(int)
    return f


def _market_close(name):
    chart = json.loads((ROOT / "data/market" / name).read_text())["chart"]["result"][0]
    dates = pd.to_datetime(chart["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
    return pd.Series(chart["indicators"]["quote"][0]["close"], index=dates, dtype=float).dropna().sort_index()


@st.cache_data(show_spinner=False, hash_funcs={pd.DatetimeIndex: lambda x: x.asi8.tobytes()})
def market_features(dates, version):
    raw = pd.read_csv(ROOT / "data/market/vix_history.csv")
    vix = raw.set_index(pd.to_datetime(raw.DATE, format="%m/%d/%Y")).CLOSE.sort_index()
    parts = []
    for name, fmt in [("treasury_archive.csv", "%m/%d/%y"), ("treasury_2025.csv", "%m/%d/%Y"), ("treasury_example.csv", "%m/%d/%Y")]:
        raw = pd.read_csv(ROOT / "data/market" / name)
        parts.append(raw.set_index(pd.to_datetime(raw.Date, format=fmt))["2 Yr"])
    treasury = pd.concat(parts, verify_integrity=True).dropna().sort_index()
    dxy, wti = _market_close("dxy.json"), _market_close("wti.json")
    f = pd.DataFrame(index=dates)
    for name, s in zip(MARKET, [vix, vix.diff(), treasury.diff() * 100, dxy.pct_change(fill_method=None) * 100, wti.diff()]):
        delays = np.ones(len(s), dtype=int)
        if name == "treasury_2y_change_bp":
            delays[s.index < "2016-10-11"] = 7
        available = s.index + pd.to_timedelta(delays, unit="D")
        s = pd.Series(s.to_numpy(), index=available)
        s = s.loc[~s.index.duplicated(keep="last")].sort_index().dropna()
        f[name] = s.reindex(dates, method="ffill", tolerance=pd.Timedelta(days=7))
    return f


def sample_pool(task="regression"):
    bars = prices()
    f = features(bars)[ORIGINAL]
    if task == "classification":
        f = f.join(market_features(bars.index, manifest()["source_commit"]))
        f = f.loc["2009-01-01":]
    return intervals(bars).set_index("signal_date").join(f, how="inner").dropna(subset=list(f.columns)).reset_index()


def chronological_split(pool):
    n = len(pool)
    val_n = test_n = round(n * 0.1)
    first_val = pool.iloc[n - val_n - test_n].trade_date
    first_test = pool.iloc[n - test_n].trade_date
    assigned = pool.copy()
    assigned["split"] = "Removed boundary"
    assigned.loc[assigned.settle_date < first_val, "split"] = "Train"
    assigned.loc[(assigned.trade_date >= first_val) & (assigned.settle_date < first_test), "split"] = "Validation"
    assigned.loc[assigned.trade_date >= first_test, "split"] = "Test"
    return assigned, {"Validation": first_val, "Test": first_test}


def split_assignments(task="regression", seed=None):
    assigned, boundaries = chronological_split(sample_pool(task))
    if seed is None:
        return assigned, boundaries
    pool = assigned.loc[assigned.split != "Removed boundary"].copy().reset_index(drop=True)
    count = pool.split.value_counts()
    order = np.random.default_rng(seed).permutation(len(pool))
    a, b = int(count["Train"]), int(count["Train"] + count["Validation"])
    pool.loc[order[:a], "split"] = "Train"
    pool.loc[order[a:b], "split"] = "Validation"
    pool.loc[order[b:], "split"] = "Test"
    return pool.sort_values("signal_date"), boundaries


def test_intervals(task="regression"):
    f, _ = split_assignments(task)
    return f.loc[f.split == "Test"].drop(columns="split").reset_index(drop=True)


def optional_config():
    return json.loads((WEB / "data/predictions.json").read_text(encoding="utf-8"))


def _checked_optional(entry):
    p = (WEB / entry["path"]).resolve()
    # Portable bundles contain only files below web/data.
    if not p.is_relative_to((WEB / "data").resolve()) or not p.is_file():
        raise ValueError("The registered artifact must exist inside web/data/.")
    if not entry.get("source_run") or not entry.get("sha256"):
        raise ValueError("Register a source run and SHA256 for each artifact.")
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    if digest != entry["sha256"]:
        raise ValueError("Artifact hash mismatch. Re-export the original result.")
    return p


def validate_predictions(raw, model_id):
    spec = MODEL_SPECS[model_id]
    prediction_col = "position" if spec["kind"] == "position" else "prediction"
    cols = ["signal_date", "trade_date", "settle_date", prediction_col]
    if not set(cols).issubset(raw.columns):
        raise ValueError("Required columns: " + ", ".join(cols))
    f = raw.copy()
    for col in cols[:3]:
        f[col] = pd.to_datetime(f[col], errors="raise")
    if f[cols[:3]].isna().any().any() or f.signal_date.duplicated().any():
        raise ValueError("Missing dates or duplicate predictions.")
    f = f.sort_values("signal_date").reset_index(drop=True)
    expected = test_intervals(spec["task"])
    if not f.signal_date.equals(expected.signal_date):
        raise ValueError(f"Expected all {len(expected)} original {spec['task']} test signal dates, with no extra dates.")
    for col in ["trade_date", "settle_date"]:
        if not f[col].equals(expected[col]):
            raise ValueError(f"{col} does not match the original market calendar.")
    for col in ["target_return", "target_class"]:
        if col in f and not np.allclose(pd.to_numeric(f[col]), expected[col], atol=1e-12, rtol=0):
            raise ValueError(f"{col} disagrees with original open-to-open labels.")
    p = pd.to_numeric(f[prediction_col], errors="raise").to_numpy(float)
    if not np.isfinite(p).all():
        raise ValueError("Predictions must be finite.")
    if spec["kind"] == "probability" and ((p < 0) | (p > 1)).any():
        raise ValueError("Probabilities must be in [0, 1].")
    if spec["kind"] == "position" and not np.isin(p, [0, 1]).all():
        raise ValueError("DDQN replay requires binary positions.")
    expected["prediction"] = p
    return expected


def available_predictions():
    valid, errors = {}, {}
    config = optional_config().get("models", {})
    for key in MODEL_SPECS:
        if key not in config:
            continue
        try:
            p = _checked_optional(config[key])
            valid[key] = validate_predictions(_csv(str(p), p.stat().st_mtime_ns), key)
        except (ValueError, KeyError, OSError, TypeError) as exc:
            errors[key] = str(exc)
    return valid, errors


def optional_states():
    entry = optional_config().get("states")
    if not entry:
        return None
    p = _checked_optional(entry)
    f = _csv(str(p), p.stat().st_mtime_ns)
    f = f.rename(columns={f.columns[0]: "signal_date"})
    f["signal_date"] = pd.to_datetime(f.signal_date)
    if f.signal_date.isna().any() or f.signal_date.duplicated().any() or not f.state.isin(["Bear", "Sideways", "Bull"]).all():
        raise ValueError("State dates must be unique; states must be Bear, Sideways, or Bull.")
    return f.sort_values("signal_date")


def asset_integrity():
    failures = []
    snapshot = manifest()
    if snapshot.get("hash_policy") != "sha256_lf_text_v1":
        raise ValueError("Unknown source snapshot hash policy.")
    for key, entry in snapshot["assets"].items():
        p = ROOT / entry["path"]
        if not p.is_file() or source_digest(p) != entry["sha256"]:
            failures.append(key)
    return failures
