"""Run the SP500 notebooks as standalone Python stages in dependency order.

Examples (from any working directory):
    py -3.12 run_sp500.py --plan
    py -3.12 run_sp500.py
    py -3.12 run_sp500.py --stages 01 02 03
    py -3.12 run_sp500.py --skip-literature
"""

import argparse
import importlib.util
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "python"
STAGES = {p.name[:2]: p for p in sorted(SCRIPTS.glob("[0-9][0-9]_*.py"))}
EXPECTED = tuple(f"{stage:02d}" for stage in range(1, 10))
LITERATURE = ("04", "05", "08", "09")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stages", nargs="+", choices=EXPECTED, metavar="STAGE",
                        help="Run selected stages in 01-09 order; prerequisites must already exist")
    parser.add_argument("--skip-literature", action="store_true",
                        help="Skip the four paper comparison tables")
    parser.add_argument("--plan", action="store_true", help="Show the steps without executing them")
    args = parser.parse_args()

    missing = sorted(set(EXPECTED) - set(STAGES))
    if missing:
        parser.error(f"Missing stage scripts: {', '.join(missing)}")
    selected = sorted(set(args.stages or EXPECTED))
    # When stage 05 is rerun before 08/09, regenerate the MLP from that new run.
    needs_mlp = "05" in selected and (any(stage in selected for stage in ("08", "09"))
                                       or not args.skip_literature)
    steps = [(f"Notebook {stage}", STAGES[stage]) for stage in selected]
    if needs_mlp:
        index = selected.index("05") + 1
        steps.insert(index, ("MLP supplement", SCRIPTS / "mlp_extension.py"))
    if not args.skip_literature:
        steps.extend((f"Literature {stage}", SCRIPTS / f"literature_{stage}.py")
                     for stage in LITERATURE if stage in selected)
    for label, script in steps:
        print(f"{label}: {script.relative_to(ROOT)}", flush=True)
    if args.plan:
        return
    if sys.version_info < (3, 12):
        parser.error("This project requires Python 3.12; use py -3.12 or the project's .venv")
    dependencies = {
        "01": ("numpy", "pandas", "matplotlib", "exchange_calendars", "IPython"),
        "02": ("numpy", "pandas", "IPython"),
        "03": ("numpy", "pandas", "matplotlib", "seaborn", "scipy", "joblib", "sklearn", "IPython"),
        "04": ("numpy", "pandas", "xgboost", "sklearn", "joblib", "IPython"),
        "05": ("numpy", "pandas", "xgboost", "sklearn", "joblib", "IPython"),
        "06": ("numpy", "pandas", "matplotlib", "xgboost", "sklearn", "IPython"),
        "07": ("numpy", "pandas", "matplotlib", "xgboost", "sklearn", "joblib", "IPython"),
        "08": ("numpy", "pandas", "matplotlib", "sklearn", "joblib", "torch", "IPython"),
        "09": ("numpy", "pandas", "matplotlib", "sklearn", "joblib", "IPython"),
    }
    required = set().union(*(dependencies[stage] for stage in selected))
    missing_modules = sorted(module for module in required
                             if importlib.util.find_spec(module) is None)
    if missing_modules:
        parser.error("Missing packages: " + ", ".join(missing_modules)
                     + ". Install requirements.txt in this Python environment first.")

    # The generated stage scripts are snapshots of notebook source. Refuse a
    # misleading run if a teammate edited a notebook without refreshing its .py.
    subprocess.run([sys.executable, str(SCRIPTS / "sync_notebooks.py"), "--check"],
                   cwd=ROOT, check=True)
    if not (ROOT / "data/raw/sp500_daily_1996-11-13_to_2026-11-12_raw.json").is_file():
        parser.error("Missing raw S&P 500 JSON under data/raw/")
    environment = dict(os.environ, MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
    # Match the thread count recorded for the original XGBoost runs.
    environment["OMP_NUM_THREADS"] = "4"
    for label, script in steps:
        print(f"\n=== {label} ===", flush=True)
        try:
            subprocess.run([sys.executable, "-X", "utf8", str(script)],
                           cwd=ROOT, env=environment, check=True)
        except subprocess.CalledProcessError as error:
            raise SystemExit(f"Stopped at {label}: {script.relative_to(ROOT)} "
                             f"exited with code {error.returncode}") from error
    print("\nCompleted. Generated data and figures are under data/ and output/.")


if __name__ == "__main__":
    main()
