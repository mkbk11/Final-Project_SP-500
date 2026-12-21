"""Standalone source from 05_regression_training.ipynb.
Notebook SHA256: bbfc298039a01673761110dd6935d18af06e6b1b95830da96e72ac10114764a0
Run from any directory; outputs go to the SP500 project.
"""

import os as _sp500_os
from pathlib import Path as _Sp500Path
_sp500_os.environ.setdefault('MPLBACKEND', 'Agg')
_sp500_os.chdir(_Sp500Path(__file__).resolve().parents[1])

# %% [markdown] notebook cell 0
# # 05 Regression
#
# Edited by Wang Hongjie
#
# Comparing **XGBoost** and **Ridge Regression** for the same batch of samples and 6 features. The target is the opening return from t+1 to t+2.
#
# Regression task: Predict the actual rate of return.
# $$
# r=\frac{Open_{t+2}}{Open_{t+1}}-1
# $$

# %% [markdown] notebook cell 1
# ## 0. Function Definition and Basic Configuration

# %% notebook cell 2
import numpy as np
import pandas as pd
import xgboost as xgb
import joblib
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import hashlib
import json
import logging
import os
import platform
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import sklearn
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score, r2_score, roc_auc_score
from IPython.display import display

# Run from SP500; all notebook helpers are local.
ROOT = Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
if not (ROOT / "run_sp500.py").is_file():
    raise FileNotFoundError("Start in the project root or its notebooks/ directory.")

# %% [markdown] notebook cell 3
# ### Path Config

# %% notebook cell 4
DATA_DIR = ROOT / "data"

CLEAN_FILE = DATA_DIR / "processed" / "sp500_clean.csv"

FEATURE_DIR = DATA_DIR / "features"

RAW_FILE = DATA_DIR / "raw" / "sp500_daily_1996-11-13_to_2026-11-12_raw.json"

ORIGINAL = [
    "return_1d", "return_5d", "return_20d", "volatility_20d",
    "intraday_return", "intraday_range",
]

BP = 10_000

# %% [markdown] notebook cell 5
# ### Table, image and file saving

# %% notebook cell 6
def display_path(path):
    """Show relative project paths and external filenames."""
    path = Path(path)
    if not path.is_absolute():
        return path.as_posix()
    try:
        return Path(os.path.relpath(path, ROOT)).as_posix()
    except ValueError:
        return path.name

def save_json(path, value):
    """Write UTF-8 JSON without nonstandard NaN or Infinity."""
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
    frame.to_csv(path, index=index, encoding="utf-8-sig", index_label="signal_date" if index else None)

def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def show_table(frame, decimals=4):
    """Display rounded values without changing saved data."""
    display(frame.round(decimals))

# %% [markdown] notebook cell 7
# ### Read up-data and Construct labels

# %% notebook cell 8
def load_prepared_samples(task):
    """Load step 02 samples and verify upstream inputs."""
    if task not in ("classification", "regression"):
        raise ValueError("Unknown task.")
    path = FEATURE_DIR / f"{task}_samples.csv"
    manifest_file = FEATURE_DIR / "feature_build.json"
    if not path.is_file() or not manifest_file.is_file():
        raise FileNotFoundError("Run steps 01 and 02 first.")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    for source in manifest["sources"]:
        if file_hash(ROOT / source["path"]) != source["sha256"]:
            raise ValueError("Upstream inputs changed; rerun step 02.")
    if file_hash(path) != manifest["outputs"][path.name]:
        raise ValueError("Feature file changed; rerun step 02.")
    samples = pd.read_csv(path, index_col="signal_date",
                          parse_dates=["signal_date", "trade_date", "settle_date"],
                          float_precision="round_trip")
    samples["target_class"] = samples["target_class"].astype("Int8")
    assert samples.index.is_monotonic_increasing and samples.index.is_unique
    return samples

# %% [markdown] notebook cell 9
# ### Divide by time and remove out-of-bounds labels

# %% notebook cell 10
def chronological_split(samples, ratios=(0.8, 0.1, 0.1)):
    """Split valid samples by date; drop targets crossing boundaries."""
    if len(ratios) != 3 or not np.isclose(sum(ratios), 1) or min(ratios) <= 0:
        raise ValueError("Provide three positive ratios summing to one.")
    val_size, test_size = (round(len(samples) * x) for x in ratios[1:])
    train_size = len(samples) - val_size - test_size
    if min(train_size, val_size, test_size) < 2:
        raise ValueError("Too few samples in a split.")
    validation_start = samples.iloc[train_size]["trade_date"]
    test_start = samples.iloc[train_size + val_size]["trade_date"]
    splits = {
        "train": samples.loc[samples.settle_date < validation_start].copy(),
        "val": samples.loc[(samples.trade_date >= validation_start) & (samples.settle_date < test_start)].copy(),
        "test": samples.loc[samples.trade_date >= test_start].copy(),
    }
    assert all(len(frame) > 0 for frame in splits.values())
    assert splits["train"].settle_date.max() <= splits["val"].index.min()
    assert splits["val"].settle_date.max() <= splits["test"].index.min()
    all_dates = pd.Index(np.concatenate([f.index.to_numpy() for f in splits.values()]))
    assert all_dates.is_unique, "Duplicate signal dates across splits."
    summary = pd.DataFrame([
        {"split": name, "samples": len(frame), "first_signal": frame.index.min(),
         "last_signal": frame.index.max(), "first_entry": frame.trade_date.min(),
         "last_settlement": frame.settle_date.max()}
        for name, frame in splits.items()
    ])
    return splits, summary

# %% [markdown] notebook cell 11
# ### Experiment catalog and round-by-round training log

# %% notebook cell 12
@dataclass
class Run:
    path: Path
    config: dict
    logger: logging.Logger

def start_run(name, config, sources):
    """Create a new run directory without overwriting results."""
    stamp = datetime.now(ZoneInfo("Asia/Singapore")).strftime("%Y%m%d_%H%M%S_%f")
    path = ROOT / "output" / name / stamp
    path.mkdir(parents=True, exist_ok=False)
    logger = logging.getLogger(f"{name}.{stamp}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    # Keep the notebook default warning format.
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
    snapshot = path / "code"
    snapshot.mkdir()
    for source in sorted((ROOT / "notebooks").glob("0[1-7]_*.ipynb")):
        if source.exists():
            shutil.copy2(source, snapshot / source.name)
    logger.info("Started %s; output directory %s", name, display_path(path))
    return Run(path, config, logger)

def stage_log(run, directory, message):
    directory.mkdir(parents=True, exist_ok=True)
    message = str(message)
    run.logger.info(message)
    with (directory / "stage.log").open("a", encoding="utf-8") as stream:
        stream.write(f"{datetime.now().isoformat(timespec='seconds')} | {message}\n")

class TrainingLog(xgb.callback.TrainingCallback):
    """Write each XGBoost round to the display and run logs."""
    def __init__(self, run, directory, every=1):
        self.run, self.directory, self.every = run, directory, every

    def after_iteration(self, model, epoch, evals_log):
        if epoch == 0 or (epoch + 1) % self.every == 0:
            values = [f"{part}.{metric}={scores[-1]:.8f}"
                      for part, metrics in evals_log.items() for metric, scores in metrics.items()]
            stage_log(self.run, self.directory, f"Round {epoch + 1} | " + " | ".join(values))
        return False

class LoggedEarlyStopping(xgb.callback.EarlyStopping):
    """Log metrics before checking early stopping, including the final round."""
    def __init__(self, run, directory, log_every=1, **kwargs):
        super().__init__(**kwargs)
        self.progress = TrainingLog(run, directory, every=log_every)

    def after_iteration(self, model, epoch, evals_log):
        self.progress.after_iteration(model, epoch, evals_log)
        return super().after_iteration(model, epoch, evals_log)

# %% [markdown] notebook cell 13
# ### Model saving, reloading and indicator calculation

# %% notebook cell 14
def predict_model(model, frame, columns, unit):
    if isinstance(model, xgb.Booster):
        result = model.predict(xgb.DMatrix(frame[columns], nthread=4))
    else:
        result = model.predict(frame[columns])
    return result / BP if unit == "basis_points" else result

def measure(task, actual, prediction, threshold=None):
    if task == "classification":
        decisions = prediction >= threshold
        return {
            "roc_auc": roc_auc_score(actual, prediction),
            "ap": average_precision_score(actual, prediction),
            "accuracy": accuracy_score(actual, decisions),
            "balanced_accuracy": balanced_accuracy_score(actual, decisions),
            "f1": f1_score(actual, decisions, zero_division=0),
        }
    error = (prediction - actual) * BP
    return {"mae_bp": np.abs(error).mean(), "rmse_bp": np.sqrt(np.mean(error ** 2)), "r2": r2_score(actual, prediction)}

def new_training_dir(run, period):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    parent = run.path if period == "holdout" else run.path / "folds" / period
    folder = parent / f"train_{stamp}"
    folder.mkdir(parents=True, exist_ok=False)
    return folder

def save_training(run, period, folder, model, splits, columns, selected, history=None):
    """Save model and train/validation predictions before testing."""
    folder.mkdir(parents=True, exist_ok=True)
    task = run.config["task"]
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

def evaluate_saved(run, period, artifact, test):
    """Reload the model and create a fresh test directory."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    parent = run.path if period == "holdout" else run.path / "folds" / period
    folder = parent / f"test_{stamp}"
    folder.mkdir(parents=True, exist_ok=False)
    selected = artifact["selected"]
    source = artifact["folder"]
    if (source / "model.ubj").exists():
        model = xgb.Booster(params={"nthread": 4})
        model.load_model(source / "model.ubj")
    else:
        model = joblib.load(source / "model.joblib")
    columns, task = selected["features"], selected["task"]
    stage_log(run, folder, f"{period} testing started | samples {len(test)} | model loaded from disk")
    prediction = predict_model(model, test, columns, selected["prediction_unit"])
    if not np.isfinite(prediction).all():
        raise ValueError("Model produced invalid predictions.")
    label = "target_class" if task == "classification" else "target_return"
    actual = test[label].to_numpy(dtype=float)
    metrics = {"period": period, "n_test": len(test), **measure(task, actual, prediction, selected.get("threshold"))}
    predictions = test[["trade_date", "settle_date", label]].assign(prediction=prediction)
    if task == "classification":
        predictions["predicted_class"] = (prediction >= selected["threshold"]).astype(int)
        metrics.update(threshold=selected["threshold"], positive_rate=float(actual.mean()))
        save_csv(folder / "confusion_matrix.csv", pd.DataFrame(
            confusion_matrix(actual, predictions.predicted_class, labels=[0, 1]),
            columns=["predicted_0", "predicted_1"]), index=False)
    else:
        # Use train median for MAE and train mean for RMSE baselines.
        predictions["constant_mean"] = selected["train_mean"]
        predictions["constant_median"] = selected["train_median"]
        metrics["constant_mae_bp"] = np.abs(actual - selected["train_median"]).mean() * BP
        metrics["constant_rmse_bp"] = np.sqrt(np.mean((actual - selected["train_mean"]) ** 2)) * BP
        metrics["delta_mae_bp"] = metrics["mae_bp"] - metrics["constant_mae_bp"]
        metrics["delta_rmse_bp"] = metrics["rmse_bp"] - metrics["constant_rmse_bp"]
    save_csv(folder / "predictions.csv", predictions)
    save_json(folder / "metrics.json", metrics)
    save_json(folder / "model_source.json", {"training_directory": str(source), "selected": selected})
    stage_log(run, folder, f"{period} testing complete | " + " | ".join(
        f"{key}={metrics[key]:.4f}" for key in (("roc_auc", "ap") if task == "classification" else ("mae_bp", "rmse_bp"))))
    return metrics, predictions

# %% [markdown] notebook cell 15
# ## 1. import and config

# %% notebook cell 16
# Reuse regression tree settings; select XGBoost rounds by MAE and ridge alpha by RMSE.
# Keep the original search range.
XGB_PARAMS = {
    "nthread": 4,                # Match the saved experiment configuration
    "tree_method": "hist",       # histogram algorithm -> speed up training
    "max_depth": 3,              # limit the depth of the decision tree -> reduce the risk of overfitting
    "eta": 0.03,                 # lr -> control the model update range in each round
    "min_child_weight": 5,       # conditions that restrict nodes from continuing to split -> reduce overfitting (accidental event)
    "subsample": 0.8,            # randomly use the training samples in each round
    "colsample_bytree": 0.9,     # randomly use the features in each tree - force the model not to rely on certain strong features
    "lambda": 5.0,               # L2 regularization -> limit model complexity
    "seed": 42,
}
MAX_ROUNDS = 400                 # max epoch
EARLY_STOPPING = 30              # stop after 30 validation rounds without improvement

ALPHAS = [0.1, 10, 100, 1_000, 10_000]

SCENARIO = "regression_comparison"
ARM_LABELS = {'baseline': 'Baseline · 6 features + XGBoost', 'final': 'Final · 6 features + Ridge'}
FEATURE_SETS = {"baseline": ORIGINAL, "final": ORIGINAL}
CONFIG = {
    "task": "regression",
    "evaluation": "single_chronological_holdout",
    "split_ratios": [0.8, 0.1, 0.1],
    "horizon_trading_days": 1,          # 1 trading day
    "positive_threshold": 0.002,        # 0.2% -> threshold
    "label": "open[t+2] / open[t+1] - 1",       # the next day to the opening of the next trading day
    "last_data_date": "2026-11-12",         # data deadline
    "seed": 42,
    "tree_params": XGB_PARAMS,
    "max_rounds": MAX_ROUNDS,
    "early_stopping": EARLY_STOPPING,
}
CONFIG["ridge_alpha_candidates"] = ALPHAS  # Compare regularization strengths on validation only
RUN = start_run(SCENARIO, CONFIG, [RAW_FILE, CLEAN_FILE, FEATURE_DIR / "regression_samples.csv", FEATURE_DIR / "feature_build.json"])
arm_runs = {}
for arm in ARM_LABELS:
    folder = RUN.path / arm
    folder.mkdir()
    arm_config = dict(CONFIG, arm=ARM_LABELS[arm], features=FEATURE_SETS[arm])
    save_json(folder / "config.json", arm_config)
    arm_runs[arm] = Run(folder, arm_config, RUN.logger)

# %% [markdown] notebook cell 17
# ## 2. Features and labels
#
# A has **6 price features**, and B has **11 features**, includes 5 cross-market features; the label is **`open[t+2]/open[t+1]-1 > 0.002`**.

# %% notebook cell 18
samples = load_prepared_samples("regression")  # Verify upstream file hashes before training
save_csv(RUN.path / "features_and_targets.csv", samples)
show_table(samples[ORIGINAL + ["target_return", "target_class"]].tail(3))

# %% [markdown] notebook cell 19
# ## 3. Single time divided by time
#
# Divide the data into training set : validation set : test set in chronological order -- **8 : 1 : 1**. Both scenarios use the same data partitioning.

# %% notebook cell 20
splits, split_summary = chronological_split(samples, CONFIG["split_ratios"])  # Remove boundary-crossing labels
save_csv(RUN.path / "split_summary.csv", split_summary, index=False)
show_table(split_summary)
RUN.logger.info("Chronological split: train %s / validation %s / test %s",
                *(len(splits[k]) for k in ("train", "val", "test")))

# %% [markdown] notebook cell 21
# ## 4. Define XGBoost training and parameter tuning functions
#
# Both schemes A/B share the **XGBoost** function, only the characteristics are different. Verify the AUC to select the best round, and verify the balanced accuracy to select the classification threshold. The function only receives training and validation data.

# %% notebook cell 22
def train_xgboost(run, stage, train, val, columns):
    """Tune on training and validation data only."""
    folder = new_training_dir(run, stage)
    stage_log(run, folder, f"{stage} XGBoost training started | train={len(train)} / val={len(val)}")
    label = "target_return"
    dtrain = xgb.DMatrix(train[columns], label=train[label], nthread=4)
    dval = xgb.DMatrix(val[columns], label=val[label], nthread=4)
    params = dict(XGB_PARAMS, objective="reg:squarederror", eval_metric="mae")
    history = {}

    # Use a fresh callback; keep trees through the best validation round.
    model = xgb.train(
        params=params,
        dtrain=dtrain,
        num_boost_round=MAX_ROUNDS,
        evals=[(dtrain, "train"), (dval, "val")],
        evals_result=history,
        callbacks=[
            # Log each round before the early-stop check.
            LoggedEarlyStopping(run, folder, log_every=1,
                rounds=EARLY_STOPPING, metric_name="mae",
                data_name="val", maximize=False, save_best=True,
            ),
        ],
        verbose_eval=False,
    )
    selected = {
        "params": params, "best_rounds": int(model.best_iteration + 1),
        "trained_rounds": len(history["val"]["mae"]),
        "validation_metric": "mae", "validation_score": float(model.best_score),
        "prediction_unit": "return",
        "training_window": "Same fixed training set",
    }

    # Retain the original squared-error training and MAE-based rounds.
    # Use RMSE to tune and evaluate the final regression arm.
    stage_log(run, folder, f"Best validation MAE round {selected['best_rounds']}")

    stage_log(run, folder, f"Trained {selected['trained_rounds']} rounds; retained best {selected['best_rounds']}-round model")
    return save_training(run, stage, folder, model, {"train": train, "val": val},
                         columns, selected, history)

# %% [markdown] notebook cell 23
# ## 5. Define the ridge regression parameter function
#
# Standardization only fits the training set; compare 5 alphas on the same verification set, and select the best one according to RMSE.

# %% notebook cell 24
def train_ridge(run, stage, train, val, columns):
    """Select alpha by validation RMSE on the fixed train split."""
    folder = new_training_dir(run, stage)
    stage_log(run, folder, f"{stage} Ridge tuning started | train={len(train)} / val={len(val)}")
    candidates, fitted = [], []
    for alpha in ALPHAS:
        candidate_dir = folder / f"alpha_{alpha:g}"
        stage_log(run, candidate_dir, f"Fitting alpha={alpha:g}")
        # Pipeline fits scaling on train only and reuses it for validation/test.
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        model.fit(train[columns], train["target_return"] * BP)
        validation_prediction_bp = model.predict(val[columns])
        error_bp = validation_prediction_bp - val["target_return"].to_numpy() * BP
        rmse_bp = float(np.sqrt(np.mean(error_bp ** 2)))
        candidates.append({"alpha": alpha, "validation_rmse_bp": rmse_bp})
        fitted.append(model)
        # Save each candidate model, predictions, and logs.
        joblib.dump(model, candidate_dir / "model.joblib")
        save_json(candidate_dir / "metrics.json", candidates[-1])
        save_csv(candidate_dir / "validation_predictions.csv", val[
            ["trade_date", "settle_date", "target_return"]
        ].assign(prediction=validation_prediction_bp / BP))
        stage_log(run, candidate_dir, f"alpha={alpha:g} | Validation RMSE={rmse_bp:.6f} bps")

    search = pd.DataFrame(candidates)
    best_index = int(search["validation_rmse_bp"].idxmin())
    selected = dict(candidates[best_index], prediction_unit="basis_points",
                    training_window="Same fixed training set")
    save_csv(folder / "alpha_search.csv", search, index=False)
    model = fitted[best_index]
    # Coefficients use scaled features; convert bps back to returns on save.
    save_csv(folder / "coefficients.csv", pd.DataFrame({
        "feature": columns, "coefficient_bp": model.named_steps["ridge"].coef_,
    }), index=False)
    stage_log(run, folder, f"Selected alpha={selected['alpha']:g}")
    return save_training(run, stage, folder, model, {"train": train, "val": val}, columns, selected)

# %% [markdown] notebook cell 25
# ## Train

# %% notebook cell 26
TRAINERS = {"baseline": train_xgboost, "final": train_ridge}
artifacts = {}  # Save each fitted model before testing
for arm in ARM_LABELS:
    RUN.logger.info("Training arm: %s", ARM_LABELS[arm])
    artifacts[arm] = TRAINERS[arm](
        arm_runs[arm], "holdout", splits["train"], splits["val"], FEATURE_SETS[arm])

# %% [markdown] notebook cell 27
# ## Test

# %% notebook cell 28
rows = []
for arm in ARM_LABELS:
    RUN.logger.info("Testing arm: %s", ARM_LABELS[arm])
    metrics, predictions = evaluate_saved(arm_runs[arm], "holdout", artifacts[arm], splits["test"])
    metrics.pop("period", None)
    rows.append(dict(scenario=ARM_LABELS[arm], **metrics))
    save_csv(arm_runs[arm].path / "test_predictions.csv", predictions)
    save_json(arm_runs[arm].path / "summary.json", metrics)
comparison = pd.DataFrame(rows)
save_csv(RUN.path / "comparison_summary.csv", comparison, index=False)
save_json(RUN.path / "status.json", {"status": "completed", "evaluation": "single_chronological_holdout"})

# %% [markdown] notebook cell 29
# ## Comparative Experiment

# %% notebook cell 30
show_table(comparison[["scenario", "n_test", "mae_bp", "rmse_bp", "constant_rmse_bp", "delta_rmse_bp"]])
print("Output directory:", display_path(RUN.path))

# %% [markdown] notebook cell 31
# ## Literature comparison
#
# [Chun, Kang, and Kim (2024)](https://doi.org/10.1186/s40854-024-00648-w) uses different samples, targets and features, for setting reference only.

