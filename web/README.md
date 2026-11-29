# SP500 Lab

The website interface is in Simplified Chinese. Internal dataset keys, saved
experiment CSV files, and downloaded CSVs retain their original field names.

Financial AI & Quantitative Trading Laboratory — an English, three-page Streamlit
application built around the project's existing research. No database, paid API,
live trading connection, model training, or network data download is needed.

## Quick start

Use **Python 3.12** (the tested version). Run from the project root:

```bash
python3.12 -m venv .venv-web
source .venv-web/bin/activate
python -m pip install -r web/requirements.txt
cd web
python -m streamlit run app.py
```

Windows PowerShell:

```powershell
py -3.12 -m venv .venv-web
.\.venv-web\Scripts\python.exe -m pip install -r web\requirements.txt
cd web
..\.venv-web\Scripts\python.exe -m streamlit run app.py
```

Open `http://localhost:8501`. Starting inside `web/` loads the light theme in
`.streamlit/config.toml`. The included `start.sh` / `start.bat` are shortcuts for
an already activated environment. The app can also run from the root with
`python -m streamlit run web/app.py`; paths do not depend on the working directory.

Install **web/requirements.txt**, not the root research environment. Do not run
`run_sp500.py` to start the website: that is a research reproduction/training entrypoint.
Keep `web/`, `data/` and `output/` in the same project root after extracting the ZIP.

## What's available in this bundle

| Page | Ready immediately | Requires original optional artifacts |
|---|---|---|
| Trading Simulator | Buy & Hold with capital/date/fee controls; equity, return, drawdown, execution signals, ledger, KPI calculations; saved model and fee comparisons | Model predictions for adjustable model backtests; saved DDQN positions for full-window replay |
| Trustworthy AI Lab | Chronological/random assignment visualization, date-level timing audit, boundary examples, all saved leakage comparisons, paired feature ablation, regime summaries | Class A/B probabilities for threshold explorer; states.csv for per-date regime timeline |
| Research Results | Nine chapters, interactive CSV-backed results, feature explorer and price history; original figures where daily traces are unavailable | Optional state trace improves the timeline; original predictions improve the model pages |

Unavailable controls explain what is missing. No generated or simulated model
predictions are shipped. The only synthetic data are small in-memory accounting
fixtures inside `tests/`; they are never loaded by the website.

## Frozen data sources

The web analysis targets repository commit
`cb680037883157e8ad4edea7b5823f0a2205074f`. Saved experimental results date from
2026-11-23 and 2026-11-24. `data/manifest.json` inside `web/` records the source
paths and SHA256 fingerprints. The app validates the snapshot at startup and stops
on an altered or missing mandatory asset. Text CSV/JSON assets are hashed with LF
line endings so Git's Windows CRLF checkout does not change the fingerprint;
all other byte changes still fail. Images are hashed byte for byte. It does not
silently choose a newer run.

Primary inputs:

- `data/raw/sp500_daily_1996-11-13_to_2026-11-12_raw.json`: 7,547 OHLCV sessions.
- Original `data/market/` VIX, Treasury, DXY and CL=F inputs. Candidate extended
  DXY/WTI and FRED spot series are not substituted.
- `output/feature_analysis/`: EDA statistics, correlations and class counts.
- `output/final_comparison/20261123_221511_421092/`: main classification/regression results.
- `output/validation_experiments/20261123_220656_137184/`: 24 saved control fits and split audit.
- `output/fusion/03_tail_analysis/20261124_151112_837544/`.
- `output/fusion/05_mlp/20261124_150456_095691/` and
  `output/fusion/06_mlp_comparison/20261124_151203_182311/`.
- `output/fusion/08_trading/20261124_151710_916960/`.
- `output/fusion/09_regime/20261124_151855_395553/`.

Verify without changing files:

```bash
python web/scripts/export_web_assets.py --verify
```

To regenerate the manifest from the committed source files after an intentional
Notebook/results update, run `python web/scripts/export_web_assets.py --sync-snapshot`
and then `--verify`. The sync refuses missing, untracked or modified source
assets; commit any intended result changes first. This command reads existing
outputs only and does not execute notebooks, inference or training.

## Add original saved predictions — without training

Use outputs from the **original completed runs**, not newly trained substitutes.
Registration copies a file into `web/data/imported/`, validates it and updates
`web/data/predictions.json`. It never writes to the original research folders.
The previous registry is preserved as `predictions.previous.json`.

From the project root:

```bash
python web/scripts/export_web_assets.py --model class_a --file /path/to/baseline/test_predictions.csv --source-run classification_comparison/ORIGINAL_RUN_ID/baseline
python web/scripts/export_web_assets.py --model class_b --file /path/to/final/test_predictions.csv --source-run classification_comparison/ORIGINAL_RUN_ID/final
python web/scripts/export_web_assets.py --model xgb_reg --file /path/to/baseline/test_predictions.csv --source-run regression_comparison/ORIGINAL_RUN_ID/baseline
python web/scripts/export_web_assets.py --model ridge --file /path/to/final/test_predictions.csv --source-run regression_comparison/ORIGINAL_RUN_ID/final
python web/scripts/export_web_assets.py --model mlp --file /path/to/mlp/test_predictions.csv --source-run fusion/05_mlp/ORIGINAL_RUN_ID
python web/scripts/export_web_assets.py --model ddqn --file /path/to/trading/DDQN_vote.csv --source-run fusion/08_trading/ORIGINAL_RUN_ID
python web/scripts/export_web_assets.py --states --file /path/to/regime/states.csv --source-run fusion/09_regime/ORIGINAL_RUN_ID
```

Replace example paths with real existing files. Restart/reload the application
after registration. No model weights, XGBoost or PyTorch installation is required.

Prediction schema:

| Field | Meaning |
|---|---|
| `signal_date` | Unique close-of-day observation date |
| `trade_date` | Next trading session's open |
| `settle_date` | Following trading session's open |
| `prediction` | Class A/B: probability in [0,1]; regression: fractional return, e.g. 0.002 means 20 bps |
| `position` | DDQN replay only: original 0/1 holding decision instead of `prediction` |
| `target_class`, `target_return` | Optional original labels; if present they must match the original prices |

The importer requires all 449 classification or 752 regression test dates, checks
entry/settlement against the original market calendar and checks labels using
three-decimal prices. Class labels use a strict >0.002 comparison with integer
milliprices. The registry records the original source-run identifier and file hash.
Dates and hashes cannot prove how a model was trained; use genuine original artifacts.

Classification defaults are the saved validation thresholds (A: 0.4277630448341369;
B: 0.4087408185005188). Regression defaults to the original fixed +20 bps rule.
Saved validation-threshold variants are shown as historical results; their missing
selection artifacts are not reverse-engineered from aggregate performance.

**DDQN:** a position file enables full-original-window replay only. The model's
state includes prior position, so cropping a saved path is not equivalent to
starting the original policy from cash on a new date. The app rejects such runs.
Changing fees only reprices the frozen policy; it does not make the policy adaptive.

## Accounting and evaluation conventions

- Signal at t close; execution at t+1 open; gross return is open[t+2]/open[t+1]−1.
- Long/cash, fractional allocation, no leverage or shorting, zero cash interest.
- Fees are single-side basis points on actual portfolio value when execution occurs.
  A continuous long position is not repurchased daily. End positions are liquidated.
- Backtests start in cash. Selected models and Buy & Hold use the same complete
  interval intersection. Missing predictions are never forward-filled. The UI
  rejects discontinuous common windows; the accounting engine can liquidate at gaps.
- Price data are index points; the account is a hypothetical allocation to index
  returns, not a claim of trading the index as a directly purchasable share.
- CAGR uses actual elapsed days and 365.25 days/year. Sharpe uses 252 sessions,
  sample SD, and risk-free rate zero, matching Notebook 08. Sparse engine-only
  paths report Sharpe as N/A rather than compressing gaps into daily observations.
- Drawdown includes initial capital and uses settlement-open account observations.
  Intraday drawdowns, dividends, slippage and market impact are not modeled.
- Number of Trades means single-side executions, matching the original `trades`.
  Completed Round Trips is also reported. Win Rate counts completed round trips
  with positive fee-adjusted P&L. Undefined metrics display N/A.
- Threshold changes affect decisions, not score-based ROC-AUC or AP. Threshold
  analysis is post-hoc on previously examined test data, not untouched validation.
- Main classification uses depth 1/min_child_weight 20 and 449 test rows; Notebook
  07 controls use depth 3/min_child_weight 5 and 752. Main regression selects
  rounds by validation MAE (test RMSE 92.6746 bps); controls use validation RMSE
  (test RMSE 91.9011 bps).
- State definitions are frozen from Notebook 09. Fewer than 20 state observations
  remain N/A. Saved state trading metrics are full-timeline attribution; the
  post-hoc common-date crop does not reset original positions/entry fees.

## Architecture

`app.py` owns navigation/theme. The three files in `pages/` render views.
`utils/data_loader.py` reads frozen sources and reconstructs deterministic labels,
features and split assignments. `backtesting.py` and `metrics.py` contain pure
calculations. `visualization.py` provides common Plotly/KPI components.

Research scripts contain top-level execution and training. The website deliberately
does not import them, call their runner, fit any model, or overwrite their results.
It also does not depend on the upstream missing feature_build.json export.
Data and pure calculations use Streamlit caches keyed by inputs and file versions.

## Tests

```bash
python -m pip install -r web/requirements-dev.txt
python -m pytest web/tests -q
```

Tests cover saved Buy & Hold metric parity, fees/holding/gaps/liquidation, initial
drawdown, win-rate semantics, capital scaling, date and unit validation, strict
labels, threshold metric invariance, exact split counts/random audit reproduction,
historical-only features, page rendering and form submission. Browser QA covers
navigation, Plotly rendering and responsive layout. See `VALIDATION.md` for the
delivery verification record.

## Deployment

Use Streamlit Community Cloud with entrypoint `web/app.py` and Python 3.12.
The app's dependencies are in the entrypoint directory (`web/requirements.txt`).
For the same theme when starting from the repository root, copy the supplied
`web/.streamlit/config.toml` to `.streamlit/config.toml` in the deployment checkout.
Include the frozen data/output assets and any registered original prediction files;
files ignored by the research repository will not appear on the server automatically.

Alternatively run on a private Linux host:

```bash
cd web
python -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

The delivery does not publish a website, push a remote branch, create a cloud
account, or start any research training job.

Official references: [navigation](https://docs.streamlit.io/develop/concepts/multipage-apps/page-and-navigation),
[caching](https://docs.streamlit.io/develop/api-reference/caching-and-state/st.cache_data),
[deployment dependencies](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies).
