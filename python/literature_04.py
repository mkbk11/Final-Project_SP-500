"""Standalone source from 04_classification_training.ipynb.
Notebook SHA256: 3b906b5d1d5c105486ae832407a13fb864e7a34f30258539bdaa083f5c6cf83d
Run from any directory; outputs go to the SP500 project.
"""

import os as _sp500_os
from pathlib import Path as _Sp500Path
_sp500_os.environ.setdefault('MPLBACKEND', 'Agg')
_sp500_os.chdir(_Sp500Path(__file__).resolve().parents[1])

# %% notebook cell 31
SECTION='04_classification'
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
runs=sorted(p for p in (ROOT/'output/classification_comparison').iterdir() if (p/'status.json').exists() and json.loads((p/'status.json').read_text())['status']=='completed')
run=runs[-1];rows=[];INPUTS=[]
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, balanced_accuracy_score, f1_score
for name,arm in [('Local Class A','baseline'),('Local Class B','final')]:
    path=run/arm/'test_predictions.csv';INPUTS.append(path)
    f=pd.read_csv(path);y=f.target_class;p=f.prediction;d=f.predicted_class
    rows.append({'origin':'local','model':name,'n':len(f),'first_signal':f.signal_date.min(),'last_signal':f.signal_date.max(),'ROC_AUC':roc_auc_score(y,p),'accuracy':accuracy_score(y,d),'F1':f1_score(y,d,zero_division=0),'AP':average_precision_score(y,p),'balanced_accuracy':balanced_accuracy_score(y,d),'test_majority_accuracy':max(y.mean(),1-y.mean()),'label':'open-to-open >0.002'})
rows += [{'origin':'paper reported','model':'Qin XGBoost','n':None,'first_signal':'NR','last_signal':'NR','ROC_AUC':.5393,'accuracy':.5360,'F1':.5550,'AP':None,'balanced_accuracy':None,'test_majority_accuracy':.5690,'label':'next adjusted close > current adjusted close'}]
PAPER={'authors':'Mingyu Qin','year':2026,'doi':'10.70267/aitia.2026412420','url':'https://journals.zeuspress.org/index.php/conference/article/download/1343/1306','location':'Table 1, PDF p5 / printed p416','publication':'conference paper','unit':'fractions, not percentages','not_reported':['AP','balanced accuracy','exact test dates','test n'],'not_reproduced':True}
literature_table=pd.DataFrame(rows)

literature_table.to_csv(LIT_OUT/'literature_comparison.csv',index=False,encoding='utf-8-sig')
(LIT_OUT/'extraction.json').write_text(json.dumps({'checked_on':'2026-11-24','paper':PAPER,'table':literature_table.replace({np.nan:None}).to_dict('records'),'input_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in INPUTS}},ensure_ascii=False,indent=2),encoding='utf-8')
display(literature_table.fillna('N/A'))
print('Saved:',LIT_OUT.relative_to(ROOT))

