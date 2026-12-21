"""Standalone source from 07_validation_experiments.ipynb.
Notebook SHA256: c9cc1964b780aed3d3e5a3eb53d6d2da6ee6b42a2b4cb868c413dc62aa83d9cd
Run from any directory; outputs go to the SP500 project.
"""

import os as _sp500_os
from pathlib import Path as _Sp500Path
_sp500_os.environ.setdefault('MPLBACKEND', 'Agg')
_sp500_os.chdir(_Sp500Path(__file__).resolve().parents[1])

# %% [markdown] notebook cell 0
# # 07 Supplementary Experiments: Data Leakage & Split Methods
#
# Edited by Fang Yuyang, Wang Hongjie
#
# **XGBoost** (same settings for all runs; **24 models** in total: 2 tasks × 12 setups)
#
# - **Experiment 1 (Data Leakage)**: Clean 6 features vs. Clean 6 features + 1 future feature (`LEAK_future_intraday_return`).
# - **Experiment 2 (Split Methods)**: Time split (reused from Exp 1) vs. 10 random splits (seeds `42`–`51`).
# - **Tasks**: Regression (predict return $r$) and Classification (predict whether $r > 0.2\%$).
#
# $$
# r_t = \frac{\text{open}_{t+2}}{\text{open}_{t+1}} - 1, \qquad
# y_t = \begin{cases}
# 1, & r_t > 0.002 \\
# 0, & r_t \le 0.002
# \end{cases}
# $$
#
# **Architecture**
# ```text
# 加载 sp500_clean.csv ➡ 构造 6 项历史特征 + 构造 t+1➡t+2 未来标签
#     │
#     ├─➡ 8:1:1 严格时序划分（剔除跨界样本）➡ 实验①: Clean(2模型) vs Leak(2模型)
#     │                                           | （复用 Clean 基线）
#     │
#     └─➡ 同样本池 10 次随机划分 + 时间审计 ➡ 实验②: Random×10(20模型) vs 时序基线
#                                                 |
#                                                 ⬇
#                                     汇总统计表 + 配对差值表 + 2×2 对比图
# ```

# %% [markdown] notebook cell 1
# ## 0. Function Definitions and Basic Configuration

# %% notebook cell 2
import numpy as np
import pandas as pd
import xgboost as xgb
import matplotlib.pyplot as plt
from fractions import Fraction
from datetime import datetime
from sklearn.metrics import roc_curve, roc_auc_score, average_precision_score, accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, r2_score
from IPython import get_ipython
import hashlib
import json
import logging
import os
import platform
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo
import joblib
import sklearn
from IPython.display import display

# Run from SP500 directory; all helper functions are inside this notebook.
ROOT = Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
if not (ROOT / "run_sp500.py").is_file():
    raise FileNotFoundError("Start in the project root or its notebooks/ directory.")

# %% [markdown] notebook cell 3
# ### Path and Feature Config

# %% notebook cell 4
DATA_DIR = ROOT / "data"

CLEAN_FILE = DATA_DIR / "processed" / "sp500_clean.csv"

RAW_FILE = DATA_DIR / "raw" / "sp500_daily_1996-11-13_to_2026-11-12_raw.json"

# 6 basic historical price features
ORIGINAL = [
    "return_1d", "return_5d", "return_20d", "volatility_20d",
    "intraday_return", "intraday_range",
]

BP = 10_000     # basis points unit: 1 BP = 0.01% = 0.0001

LAST_DATE = "2026-11-12"    # data end date

# %% [markdown] notebook cell 5
# ### Table, Image, and File Saving

# %% notebook cell 6
def display_path(path):
    """Show relative project path."""
    path = Path(path)
    if not path.is_absolute():
        return path.as_posix()
    try:
        return Path(os.path.relpath(path, ROOT)).as_posix()
    except ValueError:
        return path.name

def save_json(path, value):
    """Save dict/list as UTF-8 JSON (no NaN or Infinity)."""
    def convert(item):
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, (Path, pd.Timestamp, datetime)):
            return str(item)
        raise TypeError(f"Cannot serialize {type(item)}")
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=convert, allow_nan=False),
        encoding="utf-8",
    )

def save_csv(path, frame, index=True):
    """Save DataFrame to CSV."""
    frame.to_csv(path, index=index, encoding="utf-8-sig", index_label="signal_date" if index else None)

def file_hash(path):
    """Get SHA-256 hash of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def show_table(frame, decimals=4):
    """Display rounded table without changing original values."""
    display(frame.round(decimals))

# %% [markdown] notebook cell 7
# ### Read Upstream Daily Data

# %% notebook cell 8
def load_daily():
    """Read step 01 cleaned daily prices and check data quality."""
    if not CLEAN_FILE.is_file():
        raise FileNotFoundError("Run 01_data_preprocessing.ipynb first.")
    bars = pd.read_csv(CLEAN_FILE, parse_dates=["date"], float_precision="round_trip")
    bars = bars.set_index("date").sort_index().loc[:LAST_DATE]
    prices = ["open", "high", "low", "close"]
    bars[prices] = bars[prices].astype(float).round(3)  # keep 3 decimal places
    if not bars.index.is_unique or bars.index.hasnans:
        raise ValueError("Dates are missing or duplicated.")
    if not (np.isfinite(bars[prices]) & bars[prices].gt(0)).all().all():
        raise ValueError("Prices contain invalid values.")
    bars.index.name = "signal_date"
    return bars

# %% [markdown] notebook cell 9
# ### Experiment Folder and Round-by-Round Log

# %% notebook cell 10
@dataclass
class Run:
    """Store output folder, config, and logger for one run."""
    path: Path
    config: dict
    logger: logging.Logger

def start_run(name, config, sources):
    """Create a new output folder and save config, env, data hashes, and code copy."""
    stamp = datetime.now(ZoneInfo("Asia/Singapore")).strftime("%Y%m%d_%H%M%S_%f")
    path = ROOT / "output" / name / stamp
    path.mkdir(parents=True, exist_ok=False)
    logger = logging.getLogger(f"{name}.{stamp}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    # Print logs to both screen and run.log
    fmt = logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    for handler in (logging.FileHandler(path / "run.log", encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    config = dict(config, scenario=name, created_at=datetime.now(ZoneInfo("Asia/Singapore")).isoformat())
    save_json(path / "config.json", config)
    save_json(path / "environment.json", {
        "python": platform.python_version(), "python_executable": sys.executable,
        "numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
        "xgboost": xgb.__version__, "timezone": "Asia/Singapore",
    })
    save_json(path / "data_sources.json", [
        {"path": str(p), "sha256": file_hash(p), "bytes": p.stat().st_size}
        for p in sources
    ])
    # Save a backup copy of notebooks 01-07
    snapshot = path / "code"
    snapshot.mkdir()
    for source in sorted((ROOT / "notebooks").glob("0[1-7]_*.ipynb")):
        if source.exists():
            shutil.copy2(source, snapshot / source.name)
    logger.info("Started %s; output directory %s", name, display_path(path))
    return Run(path, config, logger)

def stage_log(run, directory, message):
    """Write a message to both run.log and stage.log."""
    directory.mkdir(parents=True, exist_ok=True)
    message = str(message)
    run.logger.info(message)
    with (directory / "stage.log").open("a", encoding="utf-8") as stream:
        stream.write(f"{datetime.now().isoformat(timespec='seconds')} | {message}\n")

class TrainingLog(xgb.callback.TrainingCallback):
    """Print train/val metrics for each XGBoost round."""
    def __init__(self, run, directory, every=1):
        self.run, self.directory, self.every = run, directory, every

    def after_iteration(self, model, epoch, evals_log):
        if epoch == 0 or (epoch + 1) % self.every == 0:
            values = [f"{part}.{metric}={scores[-1]:.8f}"
                      for part, metrics in evals_log.items() for metric, scores in metrics.items()]
            stage_log(self.run, self.directory, f"Round {epoch + 1} | " + " | ".join(values))
        return False

class LoggedEarlyStopping(xgb.callback.EarlyStopping):
    """Log metrics before early stopping check (includes the final round)."""
    def __init__(self, run, directory, log_every=1, **kwargs):
        super().__init__(**kwargs)
        self.progress = TrainingLog(run, directory, every=log_every)

    def after_iteration(self, model, epoch, evals_log):
        self.progress.after_iteration(model, epoch, evals_log)
        return super().after_iteration(model, epoch, evals_log)

# %% [markdown] notebook cell 11
# ### Model Saving, Reloading, and Metrics

# %% notebook cell 12
def predict_model(model, frame, columns, unit):
    """Run model prediction."""
    if isinstance(model, xgb.Booster):
        result = model.predict(xgb.DMatrix(frame[columns], nthread=4))
    else:
        result = model.predict(frame[columns])
    return result / BP if unit == "basis_points" else result

def measure(task, actual, prediction, threshold=None):
    """Calculate classification or regression metrics."""
    if task == "classification":
        decisions = prediction >= threshold
        return {
            "roc_auc": roc_auc_score(actual, prediction),
            "ap": average_precision_score(actual, prediction),
            "accuracy": accuracy_score(actual, decisions),
            "balanced_accuracy": balanced_accuracy_score(actual, decisions),
            "f1": f1_score(actual, decisions, zero_division=0),
        }
    error = (prediction - actual) * BP  # convert error to bps
    return {"mae_bp": np.abs(error).mean(), "rmse_bp": np.sqrt(np.mean(error ** 2)), "r2": r2_score(actual, prediction)}

def new_training_dir(run, period):
    """Create a new folder for each training run."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    parent = run.path if period == "holdout" else run.path / "folds" / period
    folder = parent / f"train_{stamp}"
    folder.mkdir(parents=True, exist_ok=False)
    return folder

def save_training(run, period, folder, model, splits, columns, selected, history=None):
    """Save model, training history, and train/val predictions."""
    folder.mkdir(parents=True, exist_ok=True)
    task = run.config["task"]
    # Save train mean & median for regression baseline at test time
    selected = dict(selected, task=task, features=list(columns),
                    train_mean=float(splits["train"].target_return.mean()),
                    train_median=float(splits["train"].target_return.median()))
    save_json(folder / "selected.json", selected)
    if isinstance(model, xgb.Booster):
        model.save_model(folder / "model.ubj")
    else:
        joblib.dump(model, folder / "model.joblib")
    if history:
        save_json(folder / "history.json", history)
        history_frame = pd.DataFrame({f"{part}_{metric}": values
                                      for part, metrics in history.items() for metric, values in metrics.items()})
        history_frame.index += 1
        history_frame.index.name = "round"
        history_frame.to_csv(folder / "history.csv", encoding="utf-8-sig")
    label = "target_class" if task == "classification" else "target_return"
    metrics = {}
    for split in ("train", "val"):
        frame = splits[split]
        prediction = predict_model(model, frame, columns, selected["prediction_unit"])
        output = frame[["trade_date", "settle_date", label]].assign(prediction=prediction)
        save_csv(folder / f"{split}_predictions.csv", output)
        metrics[split] = measure(task, frame[label].to_numpy(dtype=float), prediction, selected.get("threshold"))
    save_json(folder / "metrics.json", metrics)
    stage_log(run, folder, f"{period} training complete | selected {selected.get('alpha', selected.get('best_rounds'))}")
    return {"folder": folder, "selected": selected}

# %% [markdown] notebook cell 13
# ## Overview: Data Leakage, Split Methods & XGBoost
#
# - **Data Leakage**: Putting future data into input features makes test scores look much better than reality.
# - **Time Split vs. Random Split**: Stock prices are time-ordered. Random split mixes past and future dates, breaking real trading order.
# - **XGBoost**: Trains simple decision trees one by one to reduce prediction error:
# $$
# \hat{y}_i = \sum_{k=1}^{K} f_k(x_i)
# $$
#   - **Shallow trees** (`max_depth=3`, `lambda=5.0`): reduce overfitting.
#   - **Early stopping** (`30` rounds): keep the best validation round.

# %% [markdown] notebook cell 14
# ## 1. Common Preparation
#
# Check dates and prices (sorted, unique, positive, 3 decimal places). Drop rows without enough history or future targets. Never fill missing values with future data.

# %% notebook cell 15
# XGBoost parameters (same for all 24 experiments)
XGB_PARAMS = {
    "tree_method": "hist",     # histogram algorithm -> faster training
    "max_depth": 3,            # limit tree depth -> reduce overfitting
    "eta": 0.03,               # learning rate
    "min_child_weight": 5,     # avoid very small leaf nodes
    "subsample": 0.8,          # use 80% of train rows each round
    "colsample_bytree": 0.9,   # use 90% of features per tree
    "lambda": 5.0,             # L2 regularization -> limit complexity
    "seed": 42,                # fixed model seed
    "nthread": 4,              # CPU threads
}
MAX_ROUNDS = 400                # max boosting rounds
EARLY_STOPPING = 30             # stop after 30 val rounds without improvement
RANDOM_SEEDS = list(range(42, 52))  # 10 random split seeds
LEAK = "LEAK_future_intraday_return"

# Experiment config
CONFIG = {
    "models": {"classification": "XGBoost", "regression": "XGBoost"},
    "features": ORIGINAL, "leaked_feature": LEAK, "random_seeds": RANDOM_SEEDS,
    # train : val : test = 8 : 1 : 1
    "split_ratios": [0.8, 0.1, 0.1], "tree_params": XGB_PARAMS,
    "max_rounds": MAX_ROUNDS, "early_stopping": EARLY_STOPPING,
    "regression_objective": "reg:squarederror", "regression_selection_metric": "rmse",
    "label": "open[t+2] / open[t+1] - 1",
    "classification_threshold": 0.002,  # 0.002 = 0.2% return threshold
    "warning": "Intentional leakage is a teaching example on previously explored data",
}
RUN = start_run('validation_experiments', CONFIG, [RAW_FILE, CLEAN_FILE])

# %% [markdown] notebook cell 16
# ### 1.1 Original 6 Features and Labels
#
# All 6 features only use prices known by the close of day $t$:
#
# - `return_1d`, `return_5d`, `return_20d`: past 1 / 5 / 20-day close returns.
# - `volatility_20d`: 20-day standard deviation of `return_1d`.
# - `intraday_return`: day $t$ return from open to close ($\text{close}_t / \text{open}_t - 1$).
# - `intraday_range`: day $t$ price range ($(\text{high}_t - \text{low}_t) / \text{open}_t$).
#
# Targets use next-day open (`trade_date` $t+1$) to the following open (`settle_date` $t+2$).

# %% notebook cell 17
def build_original_features(bars):
    """Build 6 features using only prices known on signal day t."""
    close = bars["close"]
    features = pd.DataFrame(index=bars.index)
    # Past 1, 5, 20-day returns
    for days in (1, 5, 20):
        features[f"return_{days}d"] = close.pct_change(days, fill_method=None)
    # 20-day volatility
    features["volatility_20d"] = features["return_1d"].rolling(20).std(ddof=1)
    # Same-day intraday return and range
    features["intraday_return"] = close / bars["open"] - 1
    features["intraday_range"] = (bars["high"] - bars["low"]) / bars["open"]
    return features

# %% notebook cell 18
def build_targets(bars, features, positive_threshold):
    """Add trade/settle dates, target return, and binary class label."""
    dates = bars.index.to_series()
    entry_price = bars["open"].shift(-1)   # buy at t+1 open
    exit_price = bars["open"].shift(-2)    # sell at t+2 open

    samples = features.copy()
    samples["trade_date"] = dates.shift(-1)
    samples["settle_date"] = dates.shift(-2)
    samples["target_return"] = exit_price / entry_price - 1

    # Use integers + Fraction to avoid floating-point rounding errors at 0.002
    threshold = Fraction(str(positive_threshold))
    entry_integer = (entry_price * 1000).round().astype("Int64")
    exit_integer = (exit_price * 1000).round().astype("Int64")
    price_change = exit_integer - entry_integer
    is_positive = price_change * threshold.denominator > entry_integer * threshold.numerator
    samples["target_class"] = is_positive.astype("Int8")

    # Drop rows with missing history or missing future prices
    samples = samples.replace([np.inf, -np.inf], np.nan)
    required_columns = ORIGINAL + ["target_return", "target_class"]
    return samples.dropna(subset=required_columns)

# %% notebook cell 19
# Load prices, build features & labels, and show the last 3 rows
bars = load_daily()
features = build_original_features(bars)
samples = build_targets(bars, features, CONFIG["classification_threshold"])
save_csv(RUN.path / "features_and_targets.csv", samples)
show_table(samples[ORIGINAL + ["target_return", "target_class"]].tail(3))

# %% [markdown] notebook cell 20
# ### 1.2 Data Split and Time Check Functions
#
# - **Time split**: Divide data in time order (`8 : 1 : 1`) and drop samples whose target crosses the split boundary.
# - **Random split**: Randomly shuffle the exact same sample pool with the same split sizes.
# - **Audit (`audit_split`)**: Check how many training labels come from the **future** relative to each test date.

# %% notebook cell 21
def temporal_split(samples, ratios):
    """Split by time (8:1:1) and drop targets that cross split boundaries."""
    if len(ratios) != 3 or not np.isclose(sum(ratios), 1):
        raise ValueError("Split ratios must sum to one.")
    if min(ratios) <= 0:
        raise ValueError("Each split ratio must be positive.")
    validation_size = round(len(samples) * ratios[1])
    test_size = round(len(samples) * ratios[2])
    training_size = len(samples) - validation_size - test_size
    if min(training_size, validation_size, test_size) < 2:
        raise ValueError("Split is too small for training and evaluation.")

    validation_start = samples.iloc[training_size]["trade_date"]
    test_start = samples.iloc[training_size + validation_size]["trade_date"]
    # Keep train before val, and val before test (no overlap)
    train_mask = samples["settle_date"] < validation_start
    val_mask = (samples["trade_date"] >= validation_start) & (samples["settle_date"] < test_start)
    test_mask = samples["trade_date"] >= test_start
    splits = {}
    splits["train"] = samples.loc[train_mask].copy()
    splits["val"] = samples.loc[val_mask].copy()
    splits["test"] = samples.loc[test_mask].copy()
    assert splits["train"]["settle_date"].max() <= splits["val"].index.min()
    assert splits["val"]["settle_date"].max() <= splits["test"].index.min()
    return splits

# %% notebook cell 22
def random_split(pool, counts, seed):
    """Randomly shuffle rows into the same split sizes."""
    random_numbers = np.random.default_rng(seed)
    shuffled_positions = random_numbers.permutation(len(pool))
    train_end = counts["train"]
    val_end = train_end + counts["val"]
    splits = {}
    splits["train"] = pool.iloc[shuffled_positions[:train_end]].sort_index().copy()
    splits["val"] = pool.iloc[shuffled_positions[train_end:val_end]].sort_index().copy()
    splits["test"] = pool.iloc[shuffled_positions[val_end:]].sort_index().copy()
    return splits

# %% notebook cell 23
def audit_split(name, splits):
    """Check what share of training labels are still in the future at each signal date."""
    train_label_dates = splits["train"]["settle_date"].to_numpy()
    rows = []
    for part, frame in splits.items():
        future_fractions = []
        has_future_labels = []
        for signal_date in frame.index.to_numpy():
            # True means this training label was not known yet on signal_date
            future_mask = train_label_dates > signal_date
            future_fractions.append(future_mask.mean())
            has_future_labels.append(future_mask.any())
        rows.append({
            "plan": name, "split": part, "n": len(frame),
            "first_signal": frame.index.min(), "last_signal": frame.index.max(),
            "positive_rate": float(frame["target_class"].mean()),
            "return_std_bp": float(frame["target_return"].std() * BP),
            "mean_future_train_label_fraction": float(np.mean(future_fractions)),
            "any_future_train_label_fraction": float(np.mean(has_future_labels)),
        })
    return rows

# %% [markdown] notebook cell 24
# ### 1.3 Shared XGBoost Training Function
#
# All groups use the same tree parameters (max `400` rounds, early stopping `30`).
#
# - **Classification**: Stop by validation **AUC**, then pick the best threshold on validation **Balanced Accuracy**.
# - **Regression**: Train with squared error and stop by validation **RMSE**.
# - Test data is never used for training or threshold selection.

# %% notebook cell 25
def train_xgboost(run, train, val, columns):
    """Train XGBoost on train/val only, with early stopping."""
    task = run.config["task"]
    # Pick target, loss, and metric based on task
    classifier = task == "classification"
    if classifier:
        label = "target_class"
        metric = "auc"
        objective = "binary:logistic"
    else:
        label = "target_return"
        metric = CONFIG["regression_selection_metric"]
        objective = CONFIG["regression_objective"]
    folder = new_training_dir(run, "holdout")
    stage_log(run, folder, f"Training started {run.config['case']} | {task} | features={len(columns)}")
    # Convert to XGBoost DMatrix
    dtrain = xgb.DMatrix(train[columns], label=train[label], nthread=4)
    dval = xgb.DMatrix(val[columns], label=val[label], nthread=4)
    params = XGB_PARAMS.copy()
    params["objective"] = objective
    params["eval_metric"] = metric
    history = {}
    # Keep trees up to the best validation round
    model = xgb.train(
        params, dtrain, num_boost_round=MAX_ROUNDS,
        evals=[(dtrain, "train"), (dval, "val")], evals_result=history,
        callbacks=[LoggedEarlyStopping(
            run, folder, log_every=1, rounds=EARLY_STOPPING,
            metric_name=metric, data_name="val", maximize=classifier, save_best=True,
        )], verbose_eval=False,
    )
    selected = {
        "params": params, "best_rounds": int(model.best_iteration + 1),
        "trained_rounds": len(history["val"][metric]), "validation_metric": metric,
        "validation_score": float(model.best_score),
        "prediction_unit": "probability" if classifier else "return",
        "intentional_future_feature": LEAK in columns,
    }
    if classifier:
        # Pick classification threshold on validation data only
        validation_probability = model.predict(dval)
        fpr, tpr, thresholds = roc_curve(val[label], validation_probability)
        finite = np.isfinite(thresholds)
        valid_thresholds = thresholds[finite]
        # Maximizing (TPR - FPR) maximizes balanced accuracy
        threshold_scores = tpr[finite] - fpr[finite]
        best_position = np.argmax(threshold_scores)
        selected["threshold"] = float(valid_thresholds[best_position])
    stage_log(run, folder, f"Trained {selected['trained_rounds']} rounds; best round {selected['best_rounds']}")
    return save_training(run, "holdout", folder, model, {"train": train, "val": val}, columns, selected, history)

# %% [markdown] notebook cell 26
# ### 1.4 Save and Test Functions
#

# %% notebook cell 27
def fit_case(plan_name, method, seed, mode, splits):
    """Train both classification and regression for one setup."""
    trained = []
    for task in ("classification", "regression"):
        columns = ORIGINAL.copy()
        if mode == "leak":
            columns.append(LEAK)  # add future feature only in leak mode
        folder = RUN.path / plan_name / task / mode
        folder.mkdir(parents=True, exist_ok=True)
        settings = CONFIG.copy()
        settings["task"] = task
        settings["case"] = f"{plan_name}/{task}/{mode}"
        settings["method"] = method
        settings["split_seed"] = seed
        settings["feature_mode"] = mode
        settings["features"] = columns
        save_json(folder / "config.json", settings)
        subrun = Run(folder, settings, RUN.logger)
        model_record = train_xgboost(subrun, splits["train"], splits["val"], columns)
        trained.append({
            "run": subrun, "artifact": model_record, "splits": splits,
            "plan_name": plan_name, "task": task, "method": method,
            "seed": seed, "feature_mode": mode,
        })
    return trained

# %% notebook cell 28
def test_one_model(run, model_record, test):
    """Reload saved model from disk and evaluate on the test set."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder = run.path / f"test_{stamp}"
    folder.mkdir(parents=True, exist_ok=False)
    selected = model_record["selected"]
    # Load model from disk
    model = xgb.Booster(params={"nthread": 4})
    model.load_model(model_record["folder"] / "model.ubj")
    test_matrix = xgb.DMatrix(test[selected["features"]], nthread=4)
    prediction = model.predict(test_matrix)
    assert np.isfinite(prediction).all()
    stage_log(run, folder, f"Testing started: {run.config['case']}, samples={len(test)}")

    metrics = {"n_test": len(test)}
    if selected["task"] == "classification":
        label = "target_class"
        actual = test[label].to_numpy(dtype=float)
        threshold = selected["threshold"]  # threshold from validation only
        predicted_class = (prediction >= threshold).astype(int)
        metrics["roc_auc"] = roc_auc_score(actual, prediction)
        metrics["ap"] = average_precision_score(actual, prediction)
        metrics["accuracy"] = accuracy_score(actual, predicted_class)
        metrics["balanced_accuracy"] = balanced_accuracy_score(actual, predicted_class)
        metrics["f1"] = f1_score(actual, predicted_class, zero_division=0)
        metrics["threshold"] = threshold
        metrics["positive_rate"] = float(actual.mean())
        matrix = confusion_matrix(actual, predicted_class, labels=[0, 1])
        save_csv(folder / "confusion_matrix.csv", pd.DataFrame(matrix, columns=["predicted_0", "predicted_1"]), index=False)
    else:
        label = "target_return"
        actual = test[label].to_numpy(dtype=float)
        # Multiply by 10,000 to get bps
        error_bp = (prediction - actual) * BP
        metrics["mae_bp"] = np.abs(error_bp).mean()
        metrics["rmse_bp"] = np.sqrt(np.mean(error_bp ** 2))
        metrics["r2"] = r2_score(actual, prediction)
        # Compare with simple constant baselines from train set
        metrics["constant_mae_bp"] = np.abs(actual - selected["train_median"]).mean() * BP
        metrics["constant_rmse_bp"] = np.sqrt(np.mean((actual - selected["train_mean"]) ** 2)) * BP
        metrics["delta_mae_bp"] = metrics["mae_bp"] - metrics["constant_mae_bp"]
        metrics["delta_rmse_bp"] = metrics["rmse_bp"] - metrics["constant_rmse_bp"]

    predictions = test[["trade_date", "settle_date", label]].copy()
    predictions["prediction"] = prediction
    if selected["task"] == "classification":
        predictions["predicted_class"] = predicted_class
    else:
        predictions["constant_mean"] = selected["train_mean"]
        predictions["constant_median"] = selected["train_median"]
    save_csv(folder / "predictions.csv", predictions)
    save_json(folder / "metrics.json", metrics)
    save_json(folder / "model_source.json", {"training_directory": str(model_record["folder"]), "selected": selected})
    stage_log(run, folder, f"Testing complete: {metrics}")
    return metrics

# %% notebook cell 29
def test_cases(trained):
    """Test all trained models and return a summary DataFrame."""
    rows = []
    for item in trained:
        metrics = test_one_model(item["run"], item["artifact"], item["splits"]["test"])
        row = {}
        for key in ("plan_name", "task", "method", "seed", "feature_mode"):
            row[key] = item[key]
        row.update(metrics)
        rows.append(row)
    return pd.DataFrame(rows)

# %% notebook cell 30
def save_split(name, splits):
    """Save split assignments to CSV and run time audit."""
    folder = RUN.path / "splits" / name
    folder.mkdir(parents=True, exist_ok=True)
    parts = []
    for part, frame in splits.items():
        current = frame.copy()
        current["split"] = part
        parts.append(current)
    assignments = pd.concat(parts).sort_index()
    assert assignments.index.is_unique
    save_csv(folder / "assignments.csv", assignments[["split", "trade_date", "settle_date"]])
    return audit_split(name, splits)

# %% [markdown] notebook cell 31
# ## 2. Experiment 1: Data Leakage
#
# Both arms use the exact same time split and model settings. The leaked arm adds one future feature — day $t+1$ intraday return:
# $$
# \text{LEAK}_t = \frac{\text{close}_{t+1}}{\text{open}_{t+1}} - 1
# $$
# This is unknown on day $t$, and it already contains most of the target return ($\text{open}_{t+1} \to \text{open}_{t+2}$).

# %% notebook cell 32
# 1) Time split (8:1:1)
time_splits = temporal_split(samples, CONFIG["split_ratios"])
pool = pd.concat(time_splits.values()).sort_index()
counts = {}
for part, frame in time_splits.items():
    counts[part] = len(frame)
audit_rows = save_split("time", time_splits)

# 2) Build future feature: day t+1 intraday return
future_intraday = features["intraday_return"].shift(-1)

# 3) Copy clean splits and add the future feature
leak_splits = {}
for part, frame in time_splits.items():
    leaked_frame = frame.copy()
    leaked_frame[LEAK] = future_intraday.reindex(frame.index)
    leak_splits[part] = leaked_frame

# Check that all clean columns match and the leaked column is valid
for part in time_splits:
    pd.testing.assert_frame_equal(leak_splits[part].drop(columns=LEAK), time_splits[part])
    assert leak_splits[part][LEAK].notna().all()
    assert (leak_splits[part].trade_date > leak_splits[part].index).all()

save_csv(RUN.path / "intentional_leak_feature.csv", pd.concat(leak_splits.values())[[LEAK, "trade_date"]].sort_index())
show_table(pd.DataFrame(audit_rows)[["plan", "split", "n", "first_signal", "last_signal"]])

# %% [markdown] notebook cell 33
# ### 2.1 Train: Clean vs. Leaked Arm

# %% notebook cell 34
# Train clean (2 models) and leaked (2 models)
normal_models = fit_case("time", "Chronological", -1, "clean", time_splits)
leaked_models = fit_case("time", "Chronological", -1, "leak", leak_splits)
experiment1_models = normal_models + leaked_models

# %% [markdown] notebook cell 35
# ### 2.2 Test and Save Baseline Paths
#
# Test all 4 models on the same test set (`752` days) and save the clean baseline paths for Experiment 2.

# %% notebook cell 36
# Test all 4 models and save clean baseline paths for Experiment 2
experiment1_results = test_cases(experiment1_models)
baseline_results = experiment1_results.loc[experiment1_results.feature_mode == "clean"].copy()
baseline_sources = {}
for item in normal_models:
    baseline_sources[item["task"]] = str(item["artifact"]["folder"])
save_json(RUN.path / "reused_baseline.json", {"trained_in": "experiment_1", "reused_in": "experiment_2",
                                            "training_directories": baseline_sources})
save_csv(RUN.path / "experiment1_metrics.csv", experiment1_results, index=False)
show_table(experiment1_results[["task", "feature_mode", "n_test", "roc_auc", "ap", "mae_bp", "rmse_bp"]])

# %% [markdown] notebook cell 37
# ## 3. Experiment 2: Time Split vs. Random Split
#
# Use only the clean 6 features. Run **10 random splits** (`random_42` to `random_51`) and compare with the reused time baseline.
#
# Look at the audit table below: in random splits, about **50%** of training labels come from the future (`0%` in time split), and test dates cover different market periods.

# %% notebook cell 38
# Create 10 random splits from the same pool and audit future-label leakage
random_cases = []
for seed in RANDOM_SEEDS:
    plan_name = f"random_{seed}"
    splits = random_split(pool, counts, seed)
    for part in splits:
        assert len(splits[part]) == counts[part]
    pd.testing.assert_index_equal(pd.concat(splits.values()).sort_index().index, pool.index)
    assert LEAK not in splits["train"].columns
    audit_rows.extend(save_split(plan_name, splits))
    random_cases.append({"name": plan_name, "seed": seed, "splits": splits})

audit = pd.DataFrame(audit_rows)
# Verify time split has 0 future training labels in val and test
assert audit.loc[(audit.plan == "time") & audit.split.isin(["val", "test"]), "mean_future_train_label_fraction"].eq(0).all()
save_csv(RUN.path / "split_audit.csv", audit, index=False)
show_table(audit.loc[audit.split == "test"].drop(columns="split"))

# %% [markdown] notebook cell 39
# ### 3.1 Train: Random Split Group (20 Models)
#
# `10` random splits × `2` tasks = **20 models**. XGBoost seed stays `42`; only the split seed changes.

# %% notebook cell 40
# Train 10 random splits x 2 tasks = 20 models
experiment2_random_models = []
for case in random_cases:
    models = fit_case(case["name"], "Random", case["seed"], "clean", case["splits"])
    experiment2_random_models.extend(models)

# %% [markdown] notebook cell 41
# ### 3.2 Test and Combine with Time Baseline

# %% notebook cell 42
# Test the 20 random models and merge with the reused time baseline
random_results = test_cases(experiment2_random_models)
experiment2_results = pd.concat([baseline_results, random_results], ignore_index=True)
pd.testing.assert_frame_equal(experiment2_results.loc[experiment2_results.method == "Chronological"].reset_index(drop=True),
                              baseline_results.reset_index(drop=True))
save_csv(RUN.path / "experiment2_metrics.csv", experiment2_results, index=False)

# Total unique models = 4 (Exp 1) + 20 (Exp 2) = 24
results = pd.concat([experiment1_results, random_results], ignore_index=True)
assert len(results) == 4 + 2 * len(RANDOM_SEEDS)
assert len(experiment2_results) == 2 + 2 * len(RANDOM_SEEDS)
save_csv(RUN.path / "all_test_metrics.csv", results, index=False)

# %% [markdown] notebook cell 43
# ## 4. Summary
#
# Time split shows single-run scores. Random split (`10` runs) shows `mean ± std`.
# Higher is better for **ROC-AUC / AP / Balanced accuracy (↑)**; lower is better for **MAE / RMSE (↓)**.

# %% notebook cell 44
def result_table(task, columns):
    """Build summary table (exact score for 1 run, mean ± std for 10 runs)."""
    rows = []
    task_results = results.loc[results["task"] == task]
    groups = task_results.groupby(["method", "feature_mode"], sort=False)
    for (method, mode), group in groups:
        row = {"Split": method, "Features": "Original 6" if mode == "clean" else "Original 6 + future information (intentional leakage)", "Runs": len(group),
               "Test samples per run": int(group.n_test.iloc[0])}
        for column, label in columns.items():
            values = group[column]
            if len(values) == 1:
                row[label] = f"{values.iloc[0]:.4f}"
            else:
                mean_value = values.mean()
                standard_deviation = values.std(ddof=1)  # sample std
                row[label] = f"{mean_value:.4f} ± {standard_deviation:.4f}"
        rows.append(row)
    table = pd.DataFrame(rows)
    save_csv(RUN.path / f"{task}_summary.csv", table, index=False)
    return table

classification_table = result_table("classification", {
    "roc_auc": "ROC-AUC ↑", "ap": "AP ↑", "balanced_accuracy": "Balanced accuracy ↑", "positive_rate": "Positive rate"})
regression_table = result_table("regression", {
    "mae_bp": "MAE bps ↓", "rmse_bp": "RMSE bps ↓", "constant_rmse_bp": "Mean baseline RMSE", "delta_rmse_bp": "Delta RMSE vs constant"})
show_table(classification_table)
show_table(regression_table)

# %% [markdown] notebook cell 45
# ### 4.1 Experiment 1: Leaked Minus Clean (Same Test Set)
#
# Positive  $\Delta$ AUC (`+0.3439`) and negative  $\Delta$ RMSE (`-38.91 bps`) show the fake gain caused by future information.

# %% notebook cell 46
# Calculate (Leaked - Clean) on the same test set
delta_rows = []
for task, metric in (("classification", "roc_auc"), ("regression", "rmse_bp")):
    scores = experiment1_results.loc[experiment1_results.task == task].set_index("feature_mode")[metric]
    delta_rows.append({"Task": task, "Metric": metric, "Clean arm": scores["clean"], "Leaked arm": scores["leak"],
                       "Leak minus clean": scores["leak"] - scores["clean"]})
delta_table = pd.DataFrame(delta_rows)
show_table(delta_table)
save_csv(RUN.path / "experiment1_paired_effect.csv", delta_table, index=False)

# %% [markdown] notebook cell 47
# ### 4.2 Comparison Charts
#
# Row 1: Experiment 1 (Clean vs. Leakage).
# Row 2: Experiment 2 (Time vs. 10 Random Splits, error bar = sample std).

# %% notebook cell 48
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)

def draw_comparison(ax, table, task, metric, conditions, names, title):
    """Plot a 2-bar comparison (with std error bar for multi-run groups)."""
    means = []
    standard_deviations = []
    sizes = []
    for method, mode in conditions:
        mask = (table["task"] == task) & (table["method"] == method) & (table["feature_mode"] == mode)
        values = table.loc[mask, metric]
        means.append(values.mean())
        sizes.append(len(values))
        standard_deviations.append(values.std(ddof=1))
    ax.bar([0, 1], means, color=["#3977ab", "#d77d3e"])
    if sizes[1] > 1:
        ax.errorbar([1], [means[1]], yerr=[standard_deviations[1]], fmt="none", color="black", capsize=4)
    ax.set_xticks([0, 1]); ax.set_xticklabels(names)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.2)

# Plot Exp 1 (top row) and Exp 2 (bottom row)
leak_conditions = [("Chronological", "clean"), ("Chronological", "leak")]
split_conditions = [("Chronological", "clean"), ("Random", "clean")]
draw_comparison(axes[0, 0], experiment1_results, "classification", "roc_auc", leak_conditions,
                ["Clean input", "Intentional leakage"], "Experiment 1 · classification AUC ↑")
draw_comparison(axes[0, 1], experiment1_results, "regression", "rmse_bp", leak_conditions,
                ["Clean input", "Intentional leakage"], "Experiment 1 · regression RMSE (bps) ↓")
draw_comparison(axes[1, 0], experiment2_results, "classification", "roc_auc", split_conditions,
                ["Reused chronological baseline", "Random split (10 runs)"], "Experiment 2 · classification AUC ↑")
draw_comparison(axes[1, 1], experiment2_results, "regression", "rmse_bp", split_conditions,
                ["Reused chronological baseline", "Random split (10 runs)"], "Experiment 2 · regression RMSE (bps) ↓")

fig.savefig(RUN.path / "two_experiments.png", dpi=160)
if get_ipython() is not None:
    from IPython.display import display
    display(fig)
plt.close(fig)
save_json(RUN.path / "status.json", {"status": "completed", "unique_models_trained_and_tested": len(results),
                                    "normal_time_baseline_reused": True, "random_repeats": len(RANDOM_SEEDS)})
print("Output directory:", display_path(RUN.path))

