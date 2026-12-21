"""Validate frozen results, notebook sources and optionally a full local run."""
import argparse
import csv
import hashlib
import re
from pathlib import Path

from experiment_io import checked_run, current_run, read_json
from sync_notebooks import sync

ROOT = Path(__file__).resolve().parents[1]


def fingerprint(path):
    data = path.read_bytes()
    if path.suffix in {".json", ".csv", ".md", ".ipynb"}:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def validate_release():
    sync()
    for i in range(1, 10):
        path, = (ROOT / "notebooks").glob(f"{i:02d}_*.ipynb")
        if re.search(r"(?i)(?<![a-z])(?:[a-z]:(?:\\\\|/)|/home/|/users/)", path.read_text(encoding="utf-8")):
            raise ValueError(f"Remove local paths before sharing {path.name}.")
        for cell in read_json(path)["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), path.name, "exec")
    assets = read_json(ROOT / "web/data/manifest.json")["assets"]
    frozen = {row["path"]: row["sha256"] for row in assets.values()}
    extra = read_json(ROOT / "experiments/manifest.json")
    if len(frozen) != 56 or not extra:
        raise ValueError("Incomplete snapshot inventory.")
    for name, expected in {**frozen, **extra}.items():
        path = ROOT / name
        if not path.is_file() or not path.stat().st_size or fingerprint(path) != expected:
            raise ValueError(f"Missing or changed file: {name}")
    print(f"OK: 9 notebooks, {len(frozen)} web assets, {len(extra)} supplementary files.")


def validate_runs():
    print("Build:", current_run(ROOT).name)
    runs = {i: checked_run(ROOT, i) for i in ("03", "04", "05", "06", "07", "08", "09")}
    expected = {
        "03": ["acf.csv", "tail_summary.csv", "tail_acf.png"],
        "04": ["comparison_summary.csv", "split_summary.csv"],
        "05": ["comparison_summary.csv", "mlp/model.joblib", "mlp/metrics.csv",
               *[f"mlp/{part}_predictions.csv" for part in ("train", "val", "test")]],
        "06": ["classification_comparison.csv", "regression_comparison.csv",
               "mlp_comparison.csv", "final_comparison.md"],
        "07": ["all_test_metrics.csv", "split_audit.csv", "two_experiments.png"],
        "08": ["trading_metrics.csv", "prediction_metrics.csv", "equity_drawdown.png",
               "DDQN_vote.csv", "ddqn_scaler.joblib", *[f"ddqn_{s}.pt" for s in (42, 43, 44)]],
        "09": ["states.csv", "regime.joblib", "trading_by_state.csv", "prediction_by_state.csv"],
    }
    for stage, names in expected.items():
        for name in names:
            path = runs[stage] / name
            if not path.is_file() or not path.stat().st_size:
                raise ValueError(f"Missing stage {stage} output: {name}")
    for stage in ("04", "05"):
        for arm in ("baseline", "final"):
            folder = runs[stage] / arm
            train, = folder.glob("train_*")
            model = "model.joblib" if (stage, arm) == ("05", "final") else "model.ubj"
            for path in (train / model, train / "selected.json", train / "train_predictions.csv",
                         train / "val_predictions.csv", folder / "test_predictions.csv"):
                if not path.is_file() or not path.stat().st_size:
                    raise ValueError(f"Missing trained model or prediction: {path}")
    if len(list(runs["07"].rglob("*.ubj"))) != 24:
        raise ValueError("Expected 24 validation models.")
    for stage, filename, rows in [("06", "mlp_comparison.csv", 5), ("07", "all_test_metrics.csv", 24),
                                  ("08", "prediction_metrics.csv", 5)]:
        with (runs[stage] / filename).open(encoding="utf-8-sig", newline="") as stream:
            if len(list(csv.DictReader(stream))) != rows:
                raise ValueError(f"Row count mismatch: {filename}")
    print("OK: current features, model artifacts, predictions and downstream reports.")


def compare_snapshot():
    import math

    def rows(path):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))

    tables = [
        ("06", "classification_comparison", (), ("n_test", "roc_auc", "ap", "accuracy", "f1")),
        ("06", "mlp_comparison", ("model",), ("n", "mae_bp", "rmse_bp", "r2")),
        ("07", "experiment1_metrics", ("task", "feature_mode"), ("n_test", "roc_auc", "rmse_bp")),
        ("08", "trading_metrics", ("strategy",), ("n", "total_return", "max_drawdown", "sharpe", "trades")),
        ("09", "prediction_by_state", ("period", "model", "state"), ("n", "roc_auc", "rmse_bp")),
    ]
    assets = read_json(ROOT / "web/data/manifest.json")["assets"]
    for stage, name, keys, fields in tables:
        def keyed(path):
            data = rows(path)
            result = {(tuple(row[k] for k in keys) if keys else i): row for i, row in enumerate(data)}
            if not data or len(data) != len(result):
                raise ValueError(f"Missing or duplicate rows in {path.name}")
            return result

        expected = keyed(ROOT / assets[name]["path"])
        actual = keyed(checked_run(ROOT, stage) / f"{name}.csv")
        if expected.keys() != actual.keys():
            raise ValueError(f"Different rows in {name}")
        for key, row in expected.items():
            for field in fields:
                a, b = row[field], actual[key][field]
                if a == b:
                    continue
                if not a or not b or not math.isclose(float(a), float(b), abs_tol=1e-6, rel_tol=0):
                    raise ValueError(f"{name} {key} {field}: expected {a}, got {b}")
        print(f"OK: {name}, {len(actual)} rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", action="store_true", help="Also check local stages 03 through 09.")
    parser.add_argument("--compare", action="store_true", help="Compare current metrics with the release.")
    args = parser.parse_args()
    validate_release()
    if args.runs or args.compare:
        validate_runs()
    if args.compare:
        compare_snapshot()
