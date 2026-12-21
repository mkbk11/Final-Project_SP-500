"""Standalone source from 05_regression_training.ipynb.
Notebook SHA256: bbfc298039a01673761110dd6935d18af06e6b1b95830da96e72ac10114764a0
Run from any directory; outputs go to the SP500 project.
"""

import os as _sp500_os
from pathlib import Path as _Sp500Path
_sp500_os.environ.setdefault('MPLBACKEND', 'Agg')
_sp500_os.chdir(_Sp500Path(__file__).resolve().parents[1])

# %% notebook cell 32
SECTION='05_regression'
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
mlp=ROOT/json.loads((ROOT/'output/fusion/mlp_latest.json').read_text())['path']
run=ROOT/json.loads((mlp/'config.json').read_text())['source_run'];rows=[];INPUTS=[mlp/'config.json']
for name,path in [('Local Regression XGB',run/'baseline/test_predictions.csv'),('Local Ridge',run/'final/test_predictions.csv')]:
    INPUTS.append(path);f=pd.read_csv(path);y=f.target_return.to_numpy();p=f.prediction.to_numpy();mse=np.mean((y-p)**2)
    rows.append({'origin':'local','model':name,'n':len(f),'MSE_percent_squared':mse*10000,'RMSE_bps':np.sqrt(mse)*10000,'MAE_bps':abs(y-p).mean()*10000,'R2_test_mean':1-np.sum((y-p)**2)/np.sum((y-y.mean())**2),'R2_oos_20day_mean':None,'direction_accuracy':np.mean((y>0)==(p>0)),'RMSE_source':'computed from saved predictions'})
for name,mse,r2pct in [('Ridge',1.152,-17.832),('XGB',1.072,-2.093),('MLP1',1.298,-49.676),('MLP2',1.189,-25.527),('MLP3',1.123,-12.049),('MLP4',1.114,-10.307),('MLP5',1.064,-.650)]:
    rows.append({'origin':'paper reported; metric ambiguity','model':'Chun '+name,'n':2348,'paper_MSE_as_labeled':mse,'MSE_percent_squared':None,'RMSE_bps':None,'MAE_bps':None,'R2_test_mean':None,'R2_oos_20day_mean':r2pct/100,'direction_accuracy':None,'RMSE_source':'N/A: not safely derivable from ambiguous MSE label'})
PAPER={'authors':'Dohyun Chun; Jongho Kang; Jihun Kim','year':2024,'doi':'10.1186/s40854-024-00648-w','url':'https://link.springer.com/content/pdf/10.1186/s40854-024-00648-w.pdf','location':'Table 3 panel b PDF p11; Eq5; Table2 note','test':'2012-01-02 to 2020-08-31','unit':'reported R2_oos percent divided by 100; MSE kept as labeled, no RMSE conversion due internal consistency ambiguity','not_reproduced':True}
literature_table=pd.DataFrame(rows)

literature_table.to_csv(LIT_OUT/'literature_comparison.csv',index=False,encoding='utf-8-sig')
(LIT_OUT/'extraction.json').write_text(json.dumps({'checked_on':'2026-11-24','paper':PAPER,'table':literature_table.replace({np.nan:None}).to_dict('records'),'input_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in INPUTS}},ensure_ascii=False,indent=2),encoding='utf-8')
display(literature_table.fillna('N/A'))
print('Saved:',LIT_OUT.relative_to(ROOT))

