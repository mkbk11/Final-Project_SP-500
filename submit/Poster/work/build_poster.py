"""A0 research poster. Reads saved evidence only; never fits a model.

Editable SVG is the master. ReportLab embeds the same vector drawing in PDF.
The source snapshot and exact input hashes are recorded beside the deliverables.
"""
from pathlib import Path
from io import BytesIO
import base64, copy, hashlib, json, os, re, shutil, sys
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import font_manager
from PIL import Image
import qrcode
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.graphics import renderPDF
from svglib.svglib import svg2rlg
from svglib.fonts import register_font as svg_register_font

OUT = Path(__file__).resolve().parents[1]
PROJECT = Path(os.environ.get('SP500_PROJECT',str(OUT.parents[1])))
ASSETS = OUT/'assets'
FIG = ASSETS/'figures'
FIG.mkdir(exist_ok=True)
INPUTS = OUT/'sources'
INPUTS.mkdir(exist_ok=True)
FONT_REGULAR = os.environ.get('SP500_FONT_REGULAR') or font_manager.findfont(font_manager.FontProperties(family='Arial'))
FONT_BOLD = os.environ.get('SP500_FONT_BOLD') or font_manager.findfont(font_manager.FontProperties(family='Arial',weight='bold'))
for name, fn in [('Arial',FONT_REGULAR),('Arial-Bold',FONT_BOLD)]:
    pdfmetrics.registerFont(TTFont(name,str(fn)))
    font_manager.fontManager.addfont(str(fn))
pdfmetrics.registerFontFamily('Arial',normal='Arial',bold='Arial-Bold',italic='Arial',boldItalic='Arial-Bold')
svg_register_font('Arial',FONT_REGULAR,rlgFontName='Arial')
svg_register_font('Arial',FONT_BOLD,weight='bold',rlgFontName='Arial-Bold')
N = '#112D4C'
B = '#3376A0'
G = '#B58A38'
L = '#E9F0F5'
INK = '#21364B'
M = '#526778'
GRID = '#DCE4EB'
WHITE = '#FFFFFF'
plt.rcParams.update({'font.family':'Arial','font.size':15,'axes.labelsize':16,
                     'xtick.labelsize':14,'ytick.labelsize':14,'legend.fontsize':14,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#A6B5C1','axes.linewidth':0.7,
                     'text.color':INK,'axes.labelcolor':INK,'xtick.color':M,'ytick.color':M,
                     'svg.fonttype':'none','svg.hashsalt':'sp500-poster-20261129',
                     'savefig.facecolor':'white','axes.facecolor':'white'})
manifest = []
def source(rel):
    p=PROJECT/rel
    dest=INPUTS/rel
    dest.parent.mkdir(parents=True,exist_ok=True)
    if p.resolve()!=dest.resolve():shutil.copy2(p,dest)
    manifest.append({'path':str(rel),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    return p
def csv(rel, **kw): return pd.read_csv(source(rel),encoding='utf-8-sig',**kw)
def save(fig,name):
    fig.savefig(FIG/(name+'.svg'),format='svg')
    fig.savefig(FIG/(name+'.png'),dpi=220)
    plt.close(fig)
def plot(w,h): return plt.subplots(figsize=(w/72,h/72),dpi=72)
def grid(ax, axis='y'):
    ax.set_axisbelow(True);ax.grid(axis=axis,color=GRID,linewidth=.65)
    ax.tick_params(length=3,width=.6)
rawp=source('data/raw/sp500_daily_1996-11-13_to_2026-11-12_raw.json')
r=json.loads(rawp.read_text())['chart']['result'][0]
date=pd.to_datetime(r['timestamp'],unit='s',utc=True).tz_convert('America/New_York').tz_localize(None).normalize()
prices=pd.DataFrame(r['indicators']['quote'][0],index=date).sort_index()
prices[['open','high','low','close']]=prices[['open','high','low','close']].round(3)
returns=prices.open.shift(-2)/prices.open.shift(-1)-1
train=returns.loc['1996-12-12':'2020-11-11'].dropna()
assert len(prices)==7547 and len(train)==6020
cls=csv('output/final_comparison/20261123_221511_421092/classification_comparison.csv')
reg=csv('output/fusion/06_mlp_comparison/20261124_151203_182311/mlp_comparison.csv').set_index('model')
corr=csv('output/feature_analysis/feature_correlations.csv',index_col=0)
tail=csv('output/fusion/03_tail_analysis/20261124_151112_837544/tail_summary.csv').iloc[0]
quality=json.loads(source('output/preprocessing/data_quality.json').read_text())
trade=csv('output/fusion/08_trading/20261124_151710_916960/trading_metrics.csv').set_index('strategy')
cost=csv('output/fusion/08_trading/20261124_151710_916960/cost_sensitivity.csv')
state=csv('output/fusion/09_regime/20261124_151855_395553/prediction_by_state.csv')
control=csv('output/validation_experiments/20261123_220656_137184/experiment1_metrics.csv')
random=csv('output/validation_experiments/20261123_220656_137184/experiment2_metrics.csv')


# Full-history context, not a backtest price series.
f,axes=plt.subplots(2,1,figsize=(510/72,340/72),dpi=72,sharex=True,
                    gridspec_kw={'height_ratios':[2.15,1],'hspace':.11})
axes[0].plot(prices.index,prices.close,color=N,lw=1.7)
axes[0].fill_between(prices.index,prices.close,0,color=L)
axes[0].set_ylim(0,8200);axes[0].set_yticks([0,4000,8000],['0','4,000','8,000'])
axes[0].set_ylabel('Close (index points)',fontsize=15)
vol=prices.close.pct_change(fill_method=None).rolling(20).std(ddof=1)*100
axes[1].plot(vol.index,vol,color=B,lw=1.0)
axes[1].fill_between(vol.index,vol,0,color=L)
axes[1].set_ylim(0,6.2);axes[1].set_yticks([0,3,6]);axes[1].set_ylabel('Volatility (%)',fontsize=15)
axes[1].set_xticks(pd.to_datetime(['2000-01-01','2010-01-01','2020-01-01','2026-01-01']))
axes[1].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
for a in axes:
    a.set_xlim(prices.index.min(),prices.index.max());grid(a)
f.subplots_adjust(left=.16,right=.98,top=.97,bottom=.09);save(f,'02_market_history')

f,ax=plot(510,208)
z=(train-train.mean())/train.std(ddof=1)
ax.hist(z,bins=np.linspace(-10,10,81),density=True,color=B,edgecolor='white',linewidth=.35)
xx=np.linspace(-10,10,500)
ax.plot(xx,np.exp(-xx*xx/2)/np.sqrt(2*np.pi),color=G,lw=2,label='Normal reference')
for v in [-3,3]:ax.axvline(v,color=M,lw=.8,ls=(0,(3,3)))
ax.set_xlim(-10,10);ax.set_ylim(0,.68);ax.set_xticks([-10,-5,0,5,10]);ax.set_yticks([0,.3,.6])
ax.set_xlabel('Standardized target return',fontsize=15);ax.set_ylabel('Density',fontsize=15)
ax.legend(frameon=False,loc='upper right',fontsize=13);grid(ax)
f.subplots_adjust(left=.15,right=.98,top=.96,bottom=.25);save(f,'03_return_distribution')

# Native vector master: units are 0.5 mm, therefore 1 unit = 1.4173 pt.
SVG='http://www.w3.org/2000/svg';XLINK='http://www.w3.org/1999/xlink'
ET.register_namespace('',SVG);ET.register_namespace('xlink',XLINK)
root=ET.Element(f'{{{SVG}}}svg',{'width':'841mm','height':'1189mm','viewBox':'0 0 1682 2378'})
def el(tag,attrs=None,parent=root,**kw):
    a={k.replace('_','-'):str(v) for k,v in (attrs or {}).items()};a.update({k.replace('_','-'):str(v) for k,v in kw.items()})
    return ET.SubElement(parent,f'{{{SVG}}}{tag}',a)
def rect(x,y,w,h,fill,stroke='none',sw=1,rx=0,parent=root):return el('rect',x=x,y=y,width=w,height=h,fill=fill,stroke=stroke,stroke_width=sw,rx=rx,parent=parent)
def line(x1,y1,x2,y2,color=GRID,sw=1,parent=root,dash=None):
    a=dict(x1=x1,y1=y1,x2=x2,y2=y2,stroke=color,stroke_width=sw)
    if dash:a['stroke-dasharray']=dash
    return el('line',a,parent=parent)
copy_blocks=[]
checks=[]
def text(s,x,y,size=18,fill=INK,bold=False,anchor='start',parent=root,track=0,record=True):
    t=el('text',x=x,y=y,font_family='Arial',font_size=size,font_weight='bold' if bold else 'normal',fill=fill,text_anchor=anchor,letter_spacing=track,parent=parent)
    t.text=s
    if record:copy_blocks.append(s)
    width=pdfmetrics.stringWidth(s,'Arial-Bold' if bold else 'Arial',size)
    checks.append({'text':s,'x':x-(width/2 if anchor=='middle' else width if anchor=='end' else 0),'y':y-size,'w':width,'h':size*1.15})
    return t
def para(s,x,y,w,size=18,leading=25,fill=INK,bold=False):
    lines=[]
    for block in s.split('\n'):
        current=''
        for word in block.split():
            cand=(current+' '+word).strip()
            if pdfmetrics.stringWidth(cand,'Arial-Bold' if bold else 'Arial',size)>w and current:
                lines.append(current);current=word
            else:current=cand
        lines.append(current)
    for i,l in enumerate(lines): text(l,x,y+i*leading,size,fill,bold)
    return y+len(lines)*leading
def cap(s,x,y,w=510): return para(s,x,y,w,15.5,20,M)
def module(n,title,x,y,w=510):
    rect(x,y-23,37,31,N)
    text(f'{n:02}',x+18.5,y,.0+18,WHITE,True,'middle')
    text(title,x+48,y,24,N,True)
    line(x,y+13,x+w,y+13,G,2)
def fig(name,x,y,w,h):
    f=ET.parse(FIG/(name+'.svg')).getroot()
    box=list(map(float,f.get('viewBox').split()))
    g=el('g',transform=f'translate({x},{y}) scale({w/box[2]},{h/box[3]})')
    # Prefix IDs and all local references to avoid collisions between charts.
    raw=ET.tostring(f,encoding='unicode')
    ids=re.findall(r'\bid="([^"]+)"',raw)
    for old in sorted(ids,key=len,reverse=True):
        raw=raw.replace(f'id="{old}"',f'id="{name}_{old}"').replace(f'#{old})',f'#{name}_{old})').replace(f'"#{old}"',f'"#{name}_{old}"')
    f=ET.fromstring(raw)
    for child in f:
        if child.tag.split('}')[-1] not in ['metadata']:g.append(copy.deepcopy(child))
def image(p,x,y,w,h):
    im=el('image',x=x,y=y,width=w,height=h,preserveAspectRatio='xMidYMid meet')
    im.set(f'{{{XLINK}}}href','data:image/png;base64,'+base64.b64encode(Path(p).read_bytes()).decode())
def arrow(x1,y1,x2,y2,color=B):
    line(x1,y1,x2,y2,color,1.8)
    angle=np.arctan2(y2-y1,x2-x1); l=8
    pts=[(x2,y2),(x2-l*np.cos(angle-.5),y2-l*np.sin(angle-.5)),(x2-l*np.cos(angle+.5),y2-l*np.sin(angle+.5))]
    el('polygon',points=' '.join(f'{a},{b}' for a,b in pts),fill=color)
def qr(url,x,y,size):
    q=qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_M,border=4,box_size=10)
    q.add_data(url);q.make(fit=True);matrix=q.get_matrix();n=len(matrix)
    rect(x,y,size,size,WHITE)
    for row in range(n):
        for col in range(n):
            if matrix[row][col]:rect(x+col*size/n,y+row*size/n,size/n+.005,size/n+.005,N)
    return {'url':url,'x':x,'y':y,'size':size}


# Restore the original navy header, white three-column body and restrained gold rules.
def dot(x,y,r=5,color=B):return el('circle',cx=x,cy=y,r=r,fill=color)
def caption(n,s,x,y,w=510):return para(f'Fig. {n}. {s}',x,y,w,15.5,20,M)
def claim(s,x,y,w=510):return para(s,x,y,w,23,29,N,True)

rect(0,0,1682,2378,WHITE)
rect(0,0,1682,312,N)
rect(44,41,52,4,G)
text('DATA SCIENCE COURSE PROJECT',111,49,17,'#D3DFE9',True,track=1.7)
text('Beyond Prediction:',44,121,66,WHITE,True)
text('A Reliable Data Science Framework',44,181,47,WHITE,True)
text('for S&P 500 Forecasting and Trading',44,237,47,WHITE,True)
text('Wang Hongjie, Fang Yuyang, Wang Kun, Dong Zeying, Rong Jiaqi, Li Yanyi',44,281,20,'#E8EFF5')
image(ASSETS/'must_official.png',1155,75,474,103)
para('Macau University of\nScience and Technology',1190,216,420,20,27,'#E8EFF5',True)

rect(44,337,1594,87,L)
rect(44,337,5,87,G)
text('Can machine learning reliably predict the S&P 500 and',68,373,28,N,True)
text('translate its predictions into effective trading decisions?',68,407,28,N,True)

# 1. A compact, complete research workflow gives the viewer an overview first.
steps=[('COLLECT','30 years of prices'),('AUDIT','Dates, prices, volume'),('ENGINEER','Price + market features'),('PREDICT','Classify and regress'),('EVALUATE','Time and leakage checks'),('TRADE','Costs, risk, exposure')]
for i,(a,b) in enumerate(steps):
    xx=44+i*266
    text(a,xx+10,465,16,N,True,track=1)
    text(b,xx+10,494,16.5,M)
    if i<5:arrow(xx+225,474,xx+253,474,G)
caption(1,'Nine notebooks connect data preparation, forecasting and historical trading evaluation.',44,530,1594)
for xx in [570,1112]:line(xx,560,xx,2115,GRID,1)

# LEFT COLUMN: what was studied, how it was cleaned, and what EDA revealed.
x=44
module(1,'Introduction & Dataset',x,578)
for a,b,xx in [('7,547','daily observations',x),('30','years of history',x+185),('0','missing sessions',x+355)]:
    text(a,xx,647,43,N,True);text(b,xx,678,16,M)
para('Yahoo Finance daily open, high, low, close and volume, November 1996-2026. Check NYSE dates, duplicates and price bounds; retain extremes and flag one non-positive volume record.',x,719,510,19,26)
fig('02_market_history',x,810,510,340)
caption(2,'Full-sample close and 20-day volatility (not annualized). Volatility clusters over time.',x,1170)

module(2,'Exploratory Data Analysis',x,1240)
claim('Heavy tails and shared information.',x,1285)
fig('03_return_distribution',x,1320,510,208)
caption(3,'Training returns (n=6,020): 1.46% lie beyond ±3 SD, versus 0.27% for a normal model.',x,1549)

names=['return_1d','intraday_return','volatility_20d','avg_intraday_range_20d','close_vs_sma20','sma5_vs_sma20']
short=['1d return','Intraday','Vol. 20d','Range 20d','MA20 gap','MA5/20 gap']
from matplotlib.colors import LinearSegmentedColormap,to_hex
cmap=LinearSegmentedColormap.from_list('corr',[G,'#F7FAFC',B,N])
cx=x+148;cy=1640;cell=38
vals=corr.loc[names,names].to_numpy()
for i in range(6):
    text(short[i],cx-10,cy+i*cell+25,15,M,anchor='end')
    text(str(i+1),cx+i*cell+cell/2,cy-10,14,M,anchor='middle')
    for j in range(6):
        value=vals[i,j]
        rect(cx+j*cell,cy+i*cell,cell-.8,cell-.8,to_hex(cmap((value+1)/2)))
        text(f'{value:.2f}',cx+j*cell+cell/2,cy+i*cell+25,14,WHITE if value>.7 else INK,anchor='middle')
para('Pearson r\nTraining\nonly\n\nColumns:\nrow order\n1-6.',x+405,1663,105,14.5,21,M)
caption(4,'Six of 14 EDA features. Strong correlations (up to 0.9755) show overlapping information.',x,1898)

text('CLASS BALANCE / MAIN TEST SET',x,1970,16,N,True,track=.5)
pos=int(round(float(cls.iloc[0].positive_rate)*449));neg=449-pos
barx=x;barw=510;yy=1992
rect(barx,yy,barw*neg/449,28,B)
rect(barx+barw*neg/449,yy,barw*pos/449,28,G)
text('Other: 262 (58.35%)',x,2050,17,B,True)
text('>0.2%: 187 (41.65%)',x+510,2050,17,G,True,'end')
caption(5,'Unequal classes make accuracy alone incomplete.',x,2085)

# CENTER COLUMN: task definition and the protocol, in plain language.
x=586
module(3,'Methodology',x,578)
claim('Predict the next tradable return.',x,625)
para('At day t\'s close, use available history to forecast the return from the next open to the following open.',x,666,510,19,26)
rect(x,751,510,63,L)
text('r(t) = O(t+2) / O(t+1) - 1',x+255,791,28,N,True,'middle')
text('O = opening index; 1 basis point (bp) = 0.01%.',x+255,844,17,M,False,'middle')
text('Classify: is the return greater than 0.2%?',x,885,21,N,True)
text('Regress: how large is the return, in bps?',x,918,21,N,True)

# 6. Correct mapping: base features feed both tasks; external features augment B only.
rect(x,949,510,66,L)
text('6 PRICE FEATURES',x+15,976,17,N,True)
text('Momentum, volatility, intraday return and range',x+15,1001,17,M)
arrow(x+120,1017,x+120,1042,B);arrow(x+390,1017,x+390,1042,B)
rect(x,1048,240,107,WHITE,GRID)
text('CLASSIFICATION',x+13,1076,16,N,True)
text('XGBoost A: 6 / B: 11',x+13,1106,19,N,True)
para('B adds VIX, Treasury,\ndollar index and oil.',x+13,1130,217,15.5,20,M)
rect(x+270,1048,240,107,L)
text('REGRESSION',x+283,1076,16,N,True)
text('XGBoost / Ridge / MLP',x+283,1106,18,N,True)
text('MLP = neural network',x+283,1138,17,M)
caption(6,'Complementary tasks and feature ablation.',x,1185)

module(4,'Leakage-Free Evaluation',x,1240)
claim('Keep tomorrow out of training.',x,1285)
nodes=[(x+55,'t: close','Signal'),(x+255,'t+1: open','Entry'),(x+455,'t+2: open','Settlement')]
line(x+55,1344,x+455,1344,B,2)
for xx,head,foot in nodes:
    dot(xx,1344,8,G)
    text(head,xx,1321,18,N,True,'middle')
    text(foot,xx,1378,17,M,False,'middle')
by=1416
rect(x,by,398.4,22,N);rect(x+404.4,by,49.8,22,B);rect(x+460.2,by,49.8,22,G)
# Gaps excluded: widths must exactly preserve nominal 80/10/10.
for xx,label,col in [(x,'Train 80%',N),(x+182,'Validation 10%',B),(x+401,'Test 10%',G)]:
    dot(xx+4,1462,4,col);text(label,xx+15,1468,17,col)
text('Classification: 3,593 / 448 / 449',x,1506,19,N,True)
text('Regression:      6,020 / 751 / 752',x,1540,19,N,True)
caption(7,'Time-ordered partitions; classification filters 2009+.',x,1574)
para('Purge labels settling on or after the next partition\'s first entry. Fit transforms on train; select rounds and thresholds on validation. Lag external inputs; never backfill from the future.',x,1618,510,18,25)

claim('A future feature creates false skill.',x,1747)
auc_values=[float(control[(control.task=='classification')&(control.feature_mode==mode)].roc_auc.iloc[0]) for mode in ['clean','leak']]
for yy,lab,v,col in [(1798,'History only',auc_values[0],B),(1888,'Next-day intraday feature added',auc_values[1],G)]:
    text(lab,x,yy,18,N)
    text(f'{v:.3f}',x+510,yy,31,N,True,'end')
    line(x,yy+25,x+510,yy+25,GRID,5)
    line(x,yy+25,x+510*v,yy+25,col,5);dot(x+510*v,yy+25,8,col)
for v in [0,.5,1]:text(f'{v:g}',x+510*v,1951,14,M,False,'start' if v==0 else 'end' if v==1 else 'middle')
text('ROC-AUC',x+255,1977,16,M,False,'middle')
caption(8,'Intentional leakage (n=752). Regression RMSE also falls: 91.90 to 52.99 bps.',x,2016)
para('Classification control uses deeper trees; regression control selects rounds by validation RMSE.',x,2077,510,15.5,20,M)

# RIGHT COLUMN: results are followed by an interpretation, not just a metric list.
x=1128
module(5,'Experimental Results',x,578)
claim('Small gains, mixed across metrics.',x,625)
text('A: 6 features',x+180,667,16,B,True)
text('B: 11 features',x+370,667,16,G,True)
px=x+185;pw=310
def scorex(v):return px+(v-.4)/.2*pw
for yy,key,lab in [(718,'roc_auc','ROC-AUC'),(786,'balanced_accuracy','Balanced acc.'),(854,'ap','Avg. precision')]:
    a,b=[float(cls.iloc[i][key]) for i in [0,1]]
    text(lab,x,yy+6,18,N,True)
    line(px,yy,px+pw,yy,GRID,1);line(scorex(a),yy,scorex(b),yy,M,2)
    dot(scorex(a),yy,6,B);dot(scorex(b),yy,6,G)
    text(f'{a:.3f}',scorex(a),yy-14,16,B,False,'middle')
    text(f'{b:.3f}',scorex(b),yy+25,16,G,False,'middle')
for v in [.4,.5,.6]:text(f'{v:.2f}',scorex(v),910,14,M,False,'middle')
caption(9,'Main test (n=449, 2025-2026). External features lift AUC, but not average precision.',x,946)
para('AUC 0.5 = chance. Balanced accuracy weights both classes equally; higher scores are better.',x,1005,510,17,23,M)

text('REGRESSION: LOWER ERROR IS BETTER',x,1093,17,N,True,track=.2)
text('RMSE (bps)',x+510,1128,15,M,False,'end')
regrows=[('XGBoost','Regression XGB'),('Ridge','Ridge'),('MLP','MLP'),('Train mean','constant_mean'),('Train median','constant_median')]
rx=x+170;rw=240
for i,(lab,key) in enumerate(regrows):
    yy=1156+i*34;v=float(reg.loc[key,'rmse_bp'])
    text(lab,x,yy+6,18,N,key=='MLP')
    line(rx,yy,rx+rw,yy,GRID,1)
    dot(rx+(v-90)/4*rw,yy,7,G if key=='MLP' else B if i<3 else M)
    text(f'{v:.2f}',x+510,yy+6,18,N,key=='MLP','end')
for v in [90,92,94]:text(str(v),rx+(v-90)/4*rw,1328,14,M,False,'middle')
caption(10,'Test n=752 (2023-2026). Baselines use training mean/median. XGBoost selects rounds by validation MAE.',x,1360)
para('MLP has the lowest RMSE; every learned model has worse MAE than the median baseline.',x,1417,510,18,25,N)

module(6,'Trading Strategy',x,1507)
para('Regression rules buy if predicted returns exceed 0.2%. Double DQN learns long/cash actions. Buy & Hold stays invested.',x,1550,510,18,25)
text('Net return',x+137,1644,16,N,True)
text('Max. drawdown',x+420,1644,13.5,M,True,'end')
text('Held days',x+510,1644,14,M,True,'end')
trows=[('Buy & Hold','Buy hold'),('XGBoost','Regression XGB'),('Ridge','Ridge'),('MLP','MLP'),('DDQN vote','DDQN vote')]
for i,(lab,key) in enumerate(trows):
    yy=1680+i*34;row=trade.loc[key]
    text(lab,x,yy+6,17,N,key=='Buy hold')
    bx=x+128;bw=126
    rect(bx,yy-13,bw,24,L)
    rect(bx,yy-13,bw*float(row.total_return),24,G if key=='Buy hold' else B)
    text(f'{row.total_return*100:.2f}%',x+336,yy+6,16,N,True,'end')
    text(f'{row.max_drawdown*100:.2f}%',x+420,yy+6,15,M,False,'end')
    text(str(round(row.holding_time_fraction*752)),x+510,yy+6,16,M,False,'end')
caption(11,'Same 752 intervals (2023-2026); fees: 0.05% per side. Regression rules hold for just 1-10 days.',x,1853)
para('DDQN (3 seeds): 58.49-114.63%; voting earns 70.64% at 0.20% fees per side.',x,1908,510,16,21,M)

text('MARKET REGIMES / AUC',x,1974,15,N,True,track=.4)
text('A / B',x+510,1974,14,M,False,'end')
sx=x+218;sw=160
for tick in [.4,.5,.6]:text(f'{tick:.2f}',sx+(tick-.4)/.2*sw,1998,12.5,M,False,'middle')
stateplot=state[(state.period=='common_dates_posthoc')&(state.task=='classification')]
for yy,s,n in [(2020,'Bull',361),(2056,'Sideways',80)]:
    a,b=[float(stateplot[(stateplot.model==model)&(stateplot.state==s)].roc_auc.iloc[0]) for model in ['Class A','Class B']]
    text(f'{s} (n={n})',x,yy+5,16,M)
    axx=sx+(a-.4)/.2*sw;bxx=sx+(b-.4)/.2*sw
    line(sx,yy,sx+sw,yy,GRID,1);line(axx,yy,bxx,yy,M,1.5)
    dot(axx,yy,5,B);dot(bxx,yy,5,G)
    text(f'{a:.3f} / {b:.3f}',x+510,yy+5,14.5,M,False,'end')
caption(12,'Training-fitted regimes: gains vary by state. Bear scores omitted (n=8).',x,2094)

# Bottom answer: conclusion, limits, reproducibility and references.
rect(0,2160,1682,218,L)
module(7,'Conclusion',44,2184,1052)
text('Modest forecast gains. Trading depends on costs and exposure.',44,2235,25,N,True)
para('Nine notebooks and an interactive lab connect data quality, feature engineering, leakage checks, prediction and trading.',44,2273,1030,18,24,N)
para('Limits: historical test informed development; timing assumptions; no slippage/dividends. Next: frozen walk-forward and point-in-time tests.',44,2317,1030,15.5,21,M)
module(8,'Open Source',1128,2184,510)
qrs=[qr('https://github.com/mkbk11/Final-Project_SP-500',1138,2210,116),qr('https://sp500-research-lab.streamlit.app/trustworthy-ai',1362,2210,116)]
text('GitHub',1196,2350,17,N,True,'middle')
text('Streamlit Lab',1420,2350,17,N,True,'middle')
para('Code\nData\nResults',1504,2248,128,17,25,M)
text('References: Chen & Guestrin, KDD (2016); Chun et al., Financial Innovation (2024); Zejnullahu et al., arXiv:2206.14267 (2022).',44,2360,12.5,M)

# Exact source values are retained in the package; poster labels use readable rounding.
svgfile=OUT/'SP500_Poster_A0_Classic_Refined.svg'
ET.ElementTree(root).write(svgfile,encoding='utf-8',xml_declaration=True)
pdf_root=copy.deepcopy(root)
for child in list(pdf_root):
    if child.tag==f'{{{SVG}}}image':pdf_root.remove(child)
d=svg2rlg(BytesIO(ET.tostring(pdf_root)))
pdf=OUT/'SP500_Poster_A0_Classic_Refined.pdf'
W,H=841*72/25.4,1189*72/25.4
c=canvas.Canvas(str(pdf),pagesize=(W,H),pageCompression=1)
c.setTitle('Beyond Prediction: A Reliable Data Science Framework for S&P 500 Forecasting and Trading')
c.setAuthor('Wang Hongjie; Fang Yuyang; Wang Kun; Dong Zeying; Rong Jiaqi; Li Yanyi')
renderPDF.draw(d,c,0,0)
scale=W/1682
c.drawImage(str(ASSETS/'must_official.png'),1155*scale,H-178*scale,474*scale,103*scale,mask='auto')
for q in qrs:
    c.linkURL(q['url'],(q['x']*scale,H-(q['y']+q['size'])*scale,(q['x']+q['size'])*scale,H-q['y']*scale),relative=0,thickness=0)
c.showPage();c.save()
(OUT/'work/layout_checks.json').write_text(json.dumps(checks,indent=2))
(OUT/'work/qr_positions.json').write_text(json.dumps(qrs,indent=2))
(OUT/'work/copy.txt').write_text('\n'.join(copy_blocks))
(OUT/'sources/input_manifest.json').write_text(json.dumps({'original_reference_commit':'b1e8179458dc3bd6f257f8dd8da50f861ddfbd7b','files':manifest,'logo_url':'https://wm-fs2.must.edu.mo/group1/M00/09/BF/rBCDpGkn02SAaLmIAAV4E-a8_mI436.png','website_verified':'2026-11-29'},indent=2))
print(pdf)
