"""Train the MLP predictions required by Notebook 08 and 09.

The nine current notebooks do not train an MLP. This supplementary step adapts
the MLP training block from the repository's previous python/models.py. It
selects architecture and epoch on the validation period and saves predictions
for the same train/validation/test dates as the regression comparison.
"""

import hashlib
import json
import os
import platform
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["return_1d", "return_5d", "return_20d", "volatility_20d",
            "intraday_return", "intraday_range"]


def read_frame(path):
    frame = pd.read_csv(path, index_col="signal_date", float_precision="round_trip")
    frame.index = pd.to_datetime(frame.index)
    for col in ("trade_date", "settle_date"):
        if col in frame:
            frame[col] = pd.to_datetime(frame[col])
    assert frame.index.is_unique and frame.index.is_monotonic_increasing
    return frame


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str),
                          encoding="utf-8")


def latest_complete_run(name):
    directory = ROOT / "output" / name
    runs = [p for p in directory.iterdir() if (p / "status.json").is_file()
            and json.loads((p / "status.json").read_text(encoding="utf-8"))["status"] == "completed"]
    if not runs:
        raise FileNotFoundError(f"No completed {name} run; execute stage 05 first")
    return sorted(runs)[-1]


def scores(y, prediction):
    y, prediction = np.asarray(y), np.asarray(prediction)
    return {"n": len(y), "mae_bp": np.mean(abs(y - prediction)) * 10000,
            "rmse_bp": np.sqrt(np.mean((y - prediction) ** 2)) * 10000,
            "r2": r2_score(y, prediction) if len(y) > 1 and np.var(y) > 0 else np.nan,
            "direction_accuracy": np.mean((y > 0) == (prediction > 0))}


def main():
    os.chdir(ROOT)
    source_run = latest_complete_run("regression_comparison")
    source_train = sorted((source_run / "baseline").glob("train_*"))[-1]
    samples_path = ROOT / "data/features/regression_samples.csv"
    samples = read_frame(samples_path)
    parts = {split: samples.loc[read_frame(source_train / f"{split}_predictions.csv").index].copy()
             for split in ("train", "val")}
    parts["test"] = samples.loc[read_frame(source_run / "baseline/test_predictions.csv").index].copy()
    assert parts["train"].settle_date.max() <= parts["val"].index.min()
    assert parts["val"].settle_date.max() <= parts["test"].index.min()

    # Both scalers see training data only; validation chooses the model, test only reports it.
    x_scaler = StandardScaler().fit(parts["train"][FEATURES])
    y_scaler = StandardScaler().fit(parts["train"][["target_return"]])
    x = {split: x_scaler.transform(frame[FEATURES]) for split, frame in parts.items()}
    y_train = y_scaler.transform(parts["train"][["target_return"]]).ravel()
    candidates = [((32,), .001, .001), ((64, 32), .001, .001),
                  ((64, 32), .01, .0005), ((16,), .01, .001)]
    history, choices = [], []
    for candidate_id, (hidden, alpha, learning_rate) in enumerate(candidates):
        model = MLPRegressor(hidden_layer_sizes=hidden, alpha=alpha,
                             learning_rate_init=learning_rate, random_state=42,
                             early_stopping=False, max_iter=1)
        best = np.inf
        stale = 0
        for epoch in range(1, 301):
            model.partial_fit(x["train"], y_train)
            prediction = y_scaler.inverse_transform(model.predict(x["val"]).reshape(-1, 1)).ravel()
            loss = np.mean((prediction - parts["val"].target_return.to_numpy()) ** 2)
            history.append({"candidate": candidate_id, "epoch": epoch,
                            "val_mse": loss, "train_loss_standardized": model.loss_})
            if loss < best:
                best, saved, best_epoch, stale = loss, deepcopy(model), epoch, 0
            else:
                stale += 1
            if stale >= 20:
                break
        choices.append((best, candidate_id, best_epoch, saved))
        print("MLP candidate", candidate_id, "best epoch", best_epoch,
              "validation MSE", best, flush=True)
    best_loss, best_id, best_epoch, model = min(choices, key=lambda item: (item[0], item[1]))

    out = ROOT / "output/fusion/05_mlp" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    write_json(out / "environment.json", {"python": sys.version, "executable": sys.executable,
               "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__})
    inputs = [samples_path, source_run / "baseline/test_predictions.csv"] + [
        source_train / f"{split}_predictions.csv" for split in ("train", "val")]
    write_json(out / "fingerprints.json", {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                             for p in inputs})
    bundle = {"model": model, "x_scaler": x_scaler, "y_scaler": y_scaler, "features": FEATURES}
    joblib.dump(bundle, out / "model.joblib")
    reloaded = joblib.load(out / "model.joblib")
    rows = []
    for split, frame in parts.items():
        prediction = y_scaler.inverse_transform(model.predict(x[split]).reshape(-1, 1)).ravel()
        loaded_prediction = reloaded["y_scaler"].inverse_transform(
            reloaded["model"].predict(reloaded["x_scaler"].transform(frame[FEATURES])).reshape(-1, 1)
        ).ravel()
        np.testing.assert_array_equal(prediction, loaded_prediction)
        frame[["trade_date", "settle_date", "target_return", "target_class"]].assign(
            prediction=loaded_prediction).to_csv(out / f"{split}_predictions.csv")
        rows.append({"split": split, **scores(frame.target_return, loaded_prediction)})
    pd.DataFrame(history).to_csv(out / "training_history.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    write_json(out / "config.json", {"source": "previous python/models.py MLP extension",
               "seed": 42, "candidates": candidates, "selected": best_id, "epoch": best_epoch,
               "validation_mse": best_loss, "max_epochs": 300, "patience": 20,
               "features": FEATURES, "source_run": str(source_run.relative_to(ROOT)),
               "reload_exact": True})
    # Update the pointer only after the model and all three prediction files exist.
    write_json(ROOT / "output/fusion/mlp_latest.json", {"path": str(out.relative_to(ROOT))})
    print(pd.DataFrame(rows).to_string(index=False))
    print("Saved", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
