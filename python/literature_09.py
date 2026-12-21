"""Standalone source from 09_market_regime_analysis.ipynb.
Notebook SHA256: c36cee795bcf85b638eef5554390f4b5b04b19111a518fae17b9512ed576ac42
Run from any directory; outputs go to the SP500 project.
"""

import os as _sp500_os
from pathlib import Path as _Sp500Path
_sp500_os.environ.setdefault('MPLBACKEND', 'Agg')
_sp500_os.chdir(_Sp500Path(__file__).resolve().parents[1])

# %% notebook cell 11
SECTION='09_regime'
import hashlib, json
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from IPython.display import display

ROOT = Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
if not (ROOT / "run_sp500.py").is_file():
    raise FileNotFoundError("Start in the project root or its notebooks/ directory.")
TRADING_DIR = ROOT / json.loads((ROOT / "output/fusion/trading_latest.json").read_text())["path"]
LIT_OUT = ROOT / "output/literature/09_regime" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
LIT_OUT.mkdir(parents=True)
metrics_path = TRADING_DIR / "trading_metrics.csv"
f = pd.read_csv(metrics_path)
rows = [{"origin": "local full-test context", "strategy": r.strategy, "Sharpe": r.sharpe, "max_drawdown": r.max_drawdown, "period": f"{r.first_signal} to {r.last_signal}", "risk_free": "0", "cost": "5bps one-way", "state_method": "KMeans diagnostic; no regime timing strategy"} for _, r in f[f.strategy.isin(["Buy hold", "DDQN vote"])].iterrows()]
rows += [{"origin": "paper reported Table4", "strategy": name, "Sharpe": sh, "max_drawdown": mdd, "period": "2017-09 to 2020-04", "risk_free": "10-year US Treasury yield", "cost": "NR", "state_method": "HMM daily refit; factor rotation"} for name, sh, mdd in (("S&P500", -.174, .341), ("HMM factor rotation", 2.017, .1283))]
PAPER = {"authors": "Matthew Wang; Yi-Hong Lin; Ilya Mikhelson", "year": 2020, "doi": "10.3390/jrfm13120311", "url": "https://mdpi-res.com/d_attachment/jrfm/jrfm-13-00311/article_deploy/jrfm-13-00311.pdf", "location": "Table4 PDF p11; Table7 PDF p12; section4.1", "not_reproduced": True, "transaction_cost": "not established from inspected text"}
literature_table = pd.DataFrame(rows)
literature_table.to_csv(LIT_OUT / "literature_comparison.csv", index=False, encoding="utf-8-sig")
extraction = {"checked_on": "2026-11-24", "paper": PAPER, "table": literature_table.replace({np.nan: None}).to_dict("records"), "input_sha256": {str(metrics_path.relative_to(ROOT)): hashlib.sha256(metrics_path.read_bytes()).hexdigest()}}
(LIT_OUT / "extraction.json").write_text(json.dumps(extraction, ensure_ascii=False, indent=2), encoding="utf-8")
display(literature_table.fillna("N/A")); print("Saved:", LIT_OUT.relative_to(ROOT))
regime_literature = pd.DataFrame({"paper_state": ["Regime 0", "Regime 1", "Regime 2"], "SP500_unannualized_conditional_Sharpe": [.03488, .06872, -.02504], "local_state_mapping": ["not established"] * 3})
regime_literature.to_csv(LIT_OUT / "paper_state_sharpe.csv", index=False); display(regime_literature)

