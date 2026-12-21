"""Standalone source from 06_compare_results.ipynb.
Notebook SHA256: f0ec36225f6c2d71ceaa4c870911fca288c2a7f05c5a1b19b80856c428fad69f
Run from any directory; outputs go to the SP500 project.
"""

import os as _sp500_os
from pathlib import Path as _Sp500Path
_sp500_os.environ.setdefault('MPLBACKEND', 'Agg')
_sp500_os.chdir(_Sp500Path(__file__).resolve().parents[1])

# %% [markdown] notebook cell 0
# # 06 Final Result Comparison
#
# Edited by Li Yanyi, Wang Hongjie
#
# Read the test results saved by 04 and 05, check that both arms of each task use the same test samples, and export the comparison tables, figures and a short report.

# %% notebook cell 1
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import hashlib
import logging
import os
import platform
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo
import sklearn
import xgboost as xgb
from IPython.display import display

# Run from SP500; all notebook helpers are local.
ROOT = Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
if not (ROOT / "run_sp500.py").is_file():
    raise FileNotFoundError("Start in the project root or its notebooks/ directory.")

# %% [markdown] notebook cell 2
# ### Table, image and file saving
#
# Write CSV/JSON outputs and display tables and figures inside the notebook.

# %% notebook cell 3
def display_path(path):
    """Show project-relative paths; external files keep their name."""
    path = Path(path)
    if not path.is_absolute():
        return path.as_posix()
    try:
        return Path(os.path.relpath(path, ROOT)).as_posix()
    except ValueError:
        return path.name

def save_json(path, value):
    """Write UTF-8 JSON without NaN or Infinity."""
    def convert(item):
        if isinstance(item, np.generic):
            return item.item()          # NumPy scalar -> plain Python value
        if isinstance(item, (Path, pd.Timestamp, datetime)):
            return str(item)
        raise TypeError(f"Cannot serialize {type(item)}")

    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=convert, allow_nan=False),
        encoding="utf-8",
    )

def save_csv(path, frame, index=True):
    """Save a table and name its index signal_date."""
    frame.to_csv(path, index=index, encoding="utf-8-sig", index_label="signal_date" if index else None)

def file_hash(path):
    """SHA-256 of a file, used to fingerprint the inputs."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def show_table(frame, decimals=4):
    """Display rounded values without changing the saved data."""
    display(frame.round(decimals))

def show_figure(fig, path):
    """Save the figure, show it in the notebook and close it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    display(fig)
    plt.close(fig)

# %% [markdown] notebook cell 4
# ### Run folder and run log
#
# Every run gets a new timestamped folder holding the config, input fingerprints, a code snapshot and a log, so earlier results are never overwritten.

# %% notebook cell 5
@dataclass
class Run:
    path: Path
    config: dict
    logger: logging.Logger

def start_run(name, config, sources):
    """Create a new run folder without overwriting earlier results."""
    # Timestamp the folder so two runs never share a directory
    stamp = datetime.now(ZoneInfo("Asia/Singapore")).strftime("%Y%m%d_%H%M%S_%f")
    path = ROOT / "output" / name / stamp
    path.mkdir(parents=True, exist_ok=False)        # fail instead of merging into an existing run
    logger = logging.getLogger(f"{name}.{stamp}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    # Keep the default notebook warning format
    fmt = logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    for handler in (logging.FileHandler(path / "run.log", encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        handler.setFormatter(fmt)
        logger.addHandler(handler)

    # Save the settings and the environment that produced the numbers
    config = dict(config, scenario=name, created_at=datetime.now(ZoneInfo("Asia/Singapore")).isoformat())
    save_json(path / "config.json", config)
    save_json(path / "environment.json", {
        "python": platform.python_version(), "python_executable": sys.executable,
        "numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
        "xgboost": xgb.__version__, "timezone": "Asia/Singapore",
    })
    # Fingerprint every input file, so stale results can be detected later
    save_json(path / "data_sources.json", [
        {"path": str(p), "sha256": file_hash(p), "bytes": p.stat().st_size}
        for p in sources
    ])

    # Keep a copy of the notebooks this run depends on
    snapshot = path / "code"
    snapshot.mkdir()
    for source in sorted((ROOT / "notebooks").glob("0[1-7]_*.ipynb")):
        if source.exists():
            shutil.copy2(source, snapshot / source.name)

    logger.info("Started %s; output directory %s", name, display_path(path))
    return Run(path, config, logger)

# %% [markdown] notebook cell 6
# ## 1. Select completed runs
#
# By default the newest completed run is used. Fill in the two paths below only when re-checking an older run.

# %% notebook cell 7
# Leave empty for the newest completed run, or give a project-relative path
CLASSIFICATION_RUN = None  # e.g. "output/classification_comparison/20261123_220637_250154"
REGRESSION_RUN = None      # e.g. "output/regression_comparison/20261123_220645_862295"

def completed_run(scenario, explicit=None):
    """Return a folder that finished and wrote its summary table."""
    if explicit is not None:
        path = Path(explicit)
        candidates = [path if path.is_absolute() else ROOT / path]
    else:
        candidates = sorted((ROOT / "output" / scenario).glob("*"), reverse=True)

    for folder in candidates:
        status_file = folder / "status.json"
        if not status_file.is_file():
            continue
        status = json.loads(status_file.read_text(encoding="utf-8"))
        # A run counts only if it finished and left a complete summary table
        if status.get("status") == "completed" and (folder / "comparison_summary.csv").is_file():
            return folder
    raise FileNotFoundError(f"No complete {scenario} results; run the training notebook first.")

# Pick one classification run and one regression run
classification_run = completed_run("classification_comparison", CLASSIFICATION_RUN)
regression_run = completed_run("regression_comparison", REGRESSION_RUN)
print("Classification source:", classification_run.relative_to(ROOT))
print("Regression source:", regression_run.relative_to(ROOT))

# %% [markdown] notebook cell 8
# ## 2. Check that both arms share the same test samples
#
# For each task, compare signal, entry and settlement dates and the true label. Classification and regression do not need identical dates.

# %% notebook cell 9
def read_comparison(folder, task):
    """Read one finished comparison run and verify its test samples."""
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if config["task"] != task:
        raise ValueError("Task does not match the result directory.")

    label = "target_class" if task == "classification" else "target_return"
    # Predictions of the two arms saved by the training notebook
    predictions = {}
    for arm in ("baseline", "final"):
        predictions[arm] = pd.read_csv(folder / arm / "test_predictions.csv",
                                      index_col="signal_date",
                                      parse_dates=["signal_date", "trade_date", "settle_date"])

    # Both arms must score exactly the same test rows
    columns = ["trade_date", "settle_date", label]
    pd.testing.assert_frame_equal(predictions["baseline"][columns], predictions["final"][columns])

    table = pd.read_csv(folder / "comparison_summary.csv")
    assert len(table) == 2 and table["n_test"].eq(len(predictions["baseline"])).all()
    # Older runs store local labels; rows are baseline first, then final
    labels = (["Arm A · 6 features + XGBoost", "Arm B · 11 features + XGBoost"]
              if task == "classification" else
              ["Baseline · 6 features + XGBoost", "Final · 6 features + Ridge"])
    table["scenario"] = labels

    split_summary = pd.read_csv(folder / "split_summary.csv")
    return table, split_summary

classification, classification_split = read_comparison(classification_run, "classification")
regression, regression_split = read_comparison(regression_run, "regression")
# Show only the columns discussed in class
classification_metrics = ["scenario", "n_test", "roc_auc", "ap", "accuracy", "balanced_accuracy", "f1"]
regression_metrics = ["scenario", "n_test", "mae_bp", "rmse_bp", "r2", "constant_rmse_bp", "delta_rmse_bp"]
show_table(classification[classification_metrics])
show_table(regression[regression_metrics])

# %% [markdown] notebook cell 10
# ## 3. Save the comparison tables and the differences
#
# Differences are final − baseline. AUC, AP, accuracy, F1 and R² are better when higher; MAE and RMSE are better when lower.

# %% notebook cell 11
# Fingerprint the six source files of the two training runs
sources = [folder / file for folder in (classification_run, regression_run)
           for file in ("comparison_summary.csv", "split_summary.csv", "config.json")]
RUN = start_run("final_comparison", {
    "classification_run": classification_run.relative_to(ROOT).as_posix(),
    "regression_run": regression_run.relative_to(ROOT).as_posix(),
    "delta": "final minus baseline", "retraining": False,
}, sources)

# Copy the two tables into the comparison run, no retraining involved
save_csv(RUN.path / "classification_comparison.csv", classification, index=False)
save_csv(RUN.path / "regression_comparison.csv", regression, index=False)

# One row per metric: both values, the difference and the better direction
delta_rows = []
for task, table, metrics in (
    ("classification", classification, ["roc_auc", "ap", "accuracy", "balanced_accuracy", "f1"]),
    ("regression", regression, ["mae_bp", "rmse_bp", "r2"]),
):
    for metric in metrics:
        base, final = float(table.iloc[0][metric]), float(table.iloc[1][metric])
        delta_rows.append({
            "task": task, "metric": metric, "baseline": base, "final": final,
            "delta_final_minus_baseline": final - base,
            "better_direction": "lower" if metric in ("mae_bp", "rmse_bp") else "higher",
        })
deltas = pd.DataFrame(delta_rows)
save_csv(RUN.path / "metric_differences.csv", deltas, index=False)
show_table(deltas)

# %% [markdown] notebook cell 12
# ## 4. Classification and regression in one figure
#
# Top row: classification. Bottom row: regression. The dashed line is a random classifier (AUC 0.5) or the share of positive labels (AP).

# %% notebook cell 13
# 2 x 2 grid: two classification metrics above, two regression errors below
fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
colors = ["#7189a6", "#2977c9"]
for ax, table, metric, title, labels in (
    (axes[0, 0], classification, "roc_auc", "Classification ROC-AUC (higher is better)", ["A: 6 features", "B: 11 features"]),
    (axes[0, 1], classification, "ap", "Classification AP (higher is better)", ["A: 6 features", "B: 11 features"]),
    (axes[1, 0], regression, "mae_bp", "Regression MAE (bp, lower is better)", ["XGBoost", "Ridge"]),
    (axes[1, 1], regression, "rmse_bp", "Regression RMSE (bp, lower is better)", ["XGBoost", "Ridge"]),
):
    bars = ax.bar(labels, table[metric], color=colors, width=0.55)
    ax.bar_label(bars, fmt="%.4f", padding=3)       # print the value above each bar
    ax.set_title(title, fontsize=10)
    ax.set_ylim(0, max(table[metric]) * 1.2)
    ax.grid(axis="y", alpha=0.2)
    if metric in ("roc_auc", "ap"):
        # Reference level: random guessing, or the base rate of the positive class
        reference = 0.5 if metric == "roc_auc" else classification.iloc[0]["positive_rate"]
        ax.axhline(reference, color="#999999", linestyle="--", label="Reference")
        ax.legend(fontsize=8)
show_figure(fig, RUN.path / "comparison.png")

# %% [markdown] notebook cell 14
# ## 5. Export a summary for the report
#
# final_comparison.md keeps the two tables, the actual splits, the metric differences and the caveats. status.json is written last, which marks the run as completed.

# %% notebook cell 15
def markdown_table(table):
    """Render a DataFrame as a Markdown table."""
    shown = table.copy()
    for column in shown.select_dtypes(include="number").columns:
        shown[column] = shown[column].map(lambda x: f"{x:.6f}" if isinstance(x, float) else str(x))
    lines = ["| " + " | ".join(shown.columns) + " |", "| " + " | ".join(["---"] * len(shown.columns)) + " |"]
    for row in shown.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)

# Build the report section by section
report = "# Final results comparison\n\n"
report += f"Classification source:`{classification_run.relative_to(ROOT).as_posix()}`\n\n"
report += f"Regression source:`{regression_run.relative_to(ROOT).as_posix()}`\n\n"
report += "## Classification: arms A and B\n\n" + markdown_table(classification[classification_metrics]) + "\n\n"
report += "## Regression: XGBoost and Ridge\n\n" + markdown_table(regression[regression_metrics]) + "\n\n"
report += "## Actual sample splits\n\nClassification:\n\n" + markdown_table(classification_split) + "\n\n"
report += "Regression:\n\n" + markdown_table(regression_split) + "\n\n"
report += "## Metric differences (final − baseline)\n\n" + markdown_table(deltas) + "\n\n"
report += "Returns are shown in bps; 1% = 100 bps. Negative delta_rmse_bp means improvement over the training-mean baseline.\n\n"
report += "Classification changes inputs; regression changes the model. Not all 14 EDA features enter arm B.\n\n"
report += "These single historical holdouts were explored previously; small differences do not establish significance or future performance.\n"
(RUN.path / "final_comparison.md").write_text(report, encoding="utf-8")

# Mark the run completed only after every output has been written
save_json(RUN.path / "status.json", {"status": "completed"})
print("Final report:", (RUN.path / "final_comparison.md").relative_to(ROOT))

