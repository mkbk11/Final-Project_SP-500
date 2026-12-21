"""Standalone source from 08_trading_evaluation.ipynb.
Notebook SHA256: 09edc8436a8a164b8f8b2281b5ea5b41062e6d3ec18cf5022fcd343b242a6dd7
Run from any directory; outputs go to the SP500 project.
"""

import os as _sp500_os
from pathlib import Path as _Sp500Path
_sp500_os.environ.setdefault('MPLBACKEND', 'Agg')
_sp500_os.chdir(_Sp500Path(__file__).resolve().parents[1])

# %% notebook cell 11
SECTION='08_trading'
import json, hashlib
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from IPython.display import display
ROOT = Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
if not (ROOT / "run_sp500.py").is_file():
    raise FileNotFoundError("Start in the project root or its notebooks/ directory.")
LIT_OUT = ROOT/'output/literature'/SECTION/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
LIT_OUT.mkdir(parents=True)
trade_dir=ROOT/json.loads((ROOT/'output/fusion/trading_latest.json').read_text())['path'];path=trade_dir/'trading_metrics.csv';INPUTS=[path]
f=pd.read_csv(path);rows=[]
for _,r in f.iterrows():
    rows.append({'origin':'local','strategy':r.strategy,'n':r.n,'first_signal':r.first_signal,'last_signal':r.last_signal,'Sharpe':r.sharpe,'cumulative_return':r.total_return,'max_drawdown':r.max_drawdown,'annual_mean_return_paper':None,'cost':'5bps one-way; cash yield 0; final liquidation'})
for name,sh,ann in [('Market',.883,.2232),('Model 0',.785,.1977),('Model 1',.915,.2287),('Model 2',-.219,-.0547),('Model 3',.676,.1591)]:
    rows.append({'origin':'paper reported','strategy':'Zejnullahu '+name,'n':None,'first_signal':'NR (figure: autumn 2019)','last_signal':'NR (figure: autumn 2021)','Sharpe':sh,'cumulative_return':None,'max_drawdown':None,'annual_mean_return_paper':ann,'cost':'1bps turnover + 0.1bps time cost; table5/table10'})
PAPER={'authors':'Frensi Zejnullahu; Maurice Moser; Joerg Osterrieder','year':2022,'url':'https://arxiv.org/pdf/2206.14267','version':'v1','location':'Table5 PDF p12; Table10 PDF p18; Appendix7.2 PDF p17','publication':'arXiv preprint','cost_caption_ambiguity':True,'not_reproduced':True}
literature_table=pd.DataFrame(rows)

literature_table.to_csv(LIT_OUT/'literature_comparison.csv',index=False,encoding='utf-8-sig')
(LIT_OUT/'extraction.json').write_text(json.dumps({'checked_on':'2026-11-24','paper':PAPER,'table':literature_table.replace({np.nan:None}).to_dict('records'),'input_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in INPUTS}},ensure_ascii=False,indent=2),encoding='utf-8')
display(literature_table.fillna('N/A'))
print('Saved:',LIT_OUT.relative_to(ROOT))

