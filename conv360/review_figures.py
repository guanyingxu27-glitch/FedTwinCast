"""Render paired verification figures from frozen CSV files, with no learning dependency."""
from pathlib import Path
from matplotlib import use
use('Agg')
import os, sys
import matplotlib.pyplot as plt, matplotlib.font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator,FuncFormatter
from matplotlib.patches import Patch
import numpy as np, pandas as pd
ROOT=Path(__file__).resolve().parent
TABLE=ROOT/'tables';OUT=ROOT/'outputs'/'ReviewCharts'
FACE='Times New Roman'
try:fm.findfont(FACE,fallback_to_default=False)
except ValueError:
 if '--alternative-font' not in sys.argv:raise
 FACE='Liberation Serif'
plt.rcParams.update({'font.family':FACE,'font.size':9.4,'axes.labelsize':9.2,'axes.titlesize':10.1,
 'axes.titleweight':'bold','axes.labelpad':2.7,'xtick.labelsize':8.6,'ytick.labelsize':8.8,
 'ytick.major.width':.6,'xtick.major.width':.6,'ytick.major.size':2.5,'xtick.major.size':2.5,
 'xtick.major.pad':2.,'ytick.major.pad':2.5,'legend.fontsize':9.0,'axes.linewidth':.68,'axes.spines.top':True,
 'axes.spines.right':True,'lines.linewidth':1.1,'pdf.fonttype':42,'ps.fonttype':42,
 'axes.edgecolor':'#212935','text.color':'#192532','axes.labelcolor':'#16283A',
 'xtick.color':'#182434','ytick.color':'#182434','svg.fonttype':'none','svg.hashsalt':'ftc',
 'hatch.linewidth':.55,'savefig.facecolor':'white','figure.facecolor':'white'})
C='#204786';T='#14766D';P='#73579A';R='#B44255';O='#9F620D';S='#55667B';G='#8494A5';L='#C5D1DD';A='#F2F6FA'
X=['q15','q30'];TKS=['massive','clinc','banking']
TN=['MASSIVE','CLINC150','BANKING77']; sizes=['1.5B','3B']
cells=[(x,t)for t in TKS for x in X]; labels=[TN[TKS.index(t)]+', '+sizes[X.index(x)] for x,t in cells]
arms=['original','shared','low','shaped'];name=['Standard','Multi-view','FTC-R4','FTC-R4+']
def dt(n):return pd.read_csv(TABLE/'readout'/(n+'.csv'))
_inputs=set()
def read(n):
 p=TABLE/'review'/(n+'.csv')
 assert p.parent==TABLE/'review'
 _inputs.add(p)
 return pd.read_csv(p)
def record_inputs(label):
 if '--write-index' in sys.argv:
  # Only basenames and digests. Figures use distinct CSV reads; no raw predictions here.
  import hashlib, inspect, json
  def index(paths):return {u.name:hashlib.sha256(u.read_bytes()).hexdigest()for u in sorted(paths)}
  modules={Path(q.filename).resolve()for q in inspect.stack()if q.filename.endswith('.py')and Path(q.filename).name.startswith('review_fig')}
  assert modules and _inputs
  folder=OUT.parent/'ReviewSources'
  assert folder.resolve()==folder
  folder.mkdir(exist_ok=True)
  target=folder/(label+'.json')
  evidence={'figure':label,'csv':index(_inputs),'plots':index(modules)}
  with target.open('x',encoding='utf-8')as f:json.dump(evidence,f,indent=2,sort_keys=True)
 _inputs.clear()
def aligned(df,keys=cells):
 g=df.set_index(['model','task']);assert g.index.is_unique and len(g)==len(keys)
 return g.loc[keys]
def one(d):assert len(d)==1;return d.iloc[0]
def canvas(ht=2.3):return plt.figure(figsize=(7.16,ht))
def panel(f,x,y,w,h,grid='x',zero=False):
 a=f.add_axes((x,y,w,h));a.set_axisbelow(True)
 a.grid(True,axis=grid,linewidth=.48,linestyle=(0,(2,2)),color='#ACB9C6')
 if zero:
  if grid=='x':a.axvline(0,color=G,lw=.7,zorder=1)
  else:a.axhline(0,color=G,lw=.7,zorder=1)
 return a
def key(f,handles,n,y=1.0):
 f.legend(handles=handles,loc='upper center',ncol=n,bbox_to_anchor=(.5,y),columnspacing=1.65,frameon=False,handlelength=2,handletextpad=.52,borderaxespad=0.)
def marker(col,symbol,label,fill=True,line='-'):
 return Line2D([],[],color=col,marker=symbol,ls=line,ms=4.0,mew=.85,mfc=col if fill else 'white',label=label)
def rows(a,lab,show=True):
 a.set_ylim(len(lab)-.49,-.51);a.set_yticks(range(len(lab)),lab if show else ['']*len(lab))
 if not show:a.tick_params(axis='y',length=0)
def export(f,label):
 f.canvas.draw();r=f.canvas.get_renderer()
 for u in f.findobj(match=lambda item:hasattr(item,'get_text')and item.get_visible()):
  if u.get_text().strip()=='' or not hasattr(u,'get_window_extent'):continue
  b=u.get_window_extent(r)
  if b.width+b.height<3:continue
  assert b.xmin>=-1 and b.xmax<=f.bbox.width+1 and b.ymin>=-1 and b.ymax<=f.bbox.height+1,(label,u.get_text(),b.bounds)
 for ext in ['pdf','svg','png']:
  if ext!='pdf' and '--preview' in sys.argv:continue
  path=OUT/(label+'.'+ext)
  assert path.resolve()==path and path.parent==OUT
  f.savefig(path,dpi=600,metadata={'Creator':'FedTwinCast authors'} if ext!='png'else {})
 record_inputs(label)
 plt.close(f)
 print(label,flush=True)

OUT.mkdir(exist_ok=True)
assert OUT.resolve()==OUT
FTC='fedtwincast';loc='local_projection'
sym=['baseline','mean','full','singleton',loc,FTC]
tick=['Original','Mean','Full','Single','Local proj.','FedTwinCast']
pc=[G,R,P,O,T,C]
base=['ffa','flex','rot','fedex','fedotab','fedsb']
compare=base+['right',FTC,'low','shaped']
display=['FFA-LoRA','FlexLoRA','FedRot-LoRA','FedEx-LoRA','FedOTAB','Fed-SB','Full B','FedTwinCast','FTC-R4','FTC-R4+']
def name_of(m):return display[compare.index(m)] if m in compare else tick[sym.index(m)]
def highlight(a):
 for y in a.get_yticklabels():
  if y.get_text().startswith(('FedTwinCast','FTC-')):
   y.set_weight('bold');y.set_color(C)
def band(a,x,y,lo,hi,c,m='o',fill=True,z=3):
 line=a.errorbar(x,y,xerr=[np.maximum(0,x-lo),np.maximum(0,hi-x)],ecolor=c,elinewidth=.92,marker=m,ms=4.5,mec=c,mew=.85,
        mfc=c if fill else 'white',linestyle='none',capsize=2.1,zorder=z,color=c)
 return line
def axis_label(a,s,y=1.035):a.text(.5,y,s,ha='center',va='bottom',fontweight='bold',transform=a.transAxes,fontsize=10)
def numeric(v):
 if abs(v)>=1000:return f'{v:,.0f}'
 if abs(v)>=10:return f'{v:.1f}'
 if abs(v)>0:return f'{v:.2f}'
 return '0'
def lbar(a,y,data,palette,limit,formats=lambda z:f'{z:.2f}',dx=.025):
 for i,(v,c) in enumerate(zip(data,palette)):
  a.hlines(y[i],0,v,colors=c,lw=1.15)
  a.plot(v,y[i],marker='D'if c==C else'o',mec=c,mew=.7,ms=4.6,mfc=c if c==C else 'white',zorder=4,clip_on=False)
  a.text(v+limit*dx,y[i],formats(v),va='center',ha='left',color=c,fontsize=8.5,fontweight='bold' if c==C else 'normal')
 a.set_xlim(-.018*limit,limit)
def twice(a,Y):
 Y=np.asarray(Y);a.set_yticks(Y)
def ink(y):return C if y==FTC else S

def protection():
 # Two denominators. State ablations keep the group labels, candidates and masks intact.
 t=read('exact_totals').set_index('method')
 f=canvas(2.46);ii=np.arange(8)
 names=['Keep original','Zero state','Last bitmap','Group centroid','Group mean','Full reception','Single packet','FedTwinCast']
 order=['baseline','zero_predictor','last_bitmap','group_centroid','mean','full','singleton',FTC]
 colors=[S,T,T,T,R,P,O,C]
 for ix,(metric,title,den) in enumerate([('miss_rate','(a) False acceptance','Rejected by reference (%)'),('lost_rate','(b) False rejection','Accepted by reference (%)')]):
  a=panel(f,.15+ix*.449,.202,.373,.686)
  for j in range(1,4):a.axhspan(j-.5,j+.5,color='#F1F8F7',lw=0,zorder=0)
  rows(a,names,ix==0);highlight(a)
  lbar(a,ii,t.loc[order,metric],colors,127.,lambda v:'0' if not v else f'{v:.2f}',.022)
  a.set_xticks([0,25,50,75,100]);a.set_xlabel(den);axis_label(a,title)
 export(f,'R01-Independent')
 f=canvas(2.01);g=read('opportunity_fraction').set_index('method')
 colors=[R,P,O];ms=['mean','full','singleton']
 for j,(v,label) in enumerate([(100*g.both/g.helped,'(a) Matched improvements'),(g.common_mass_pct,'(b) Matched reduction')]):
  a=panel(f,.14+j*.443,.25,.386,.61)
  y=np.arange(3);rows(a,['Group mean','Full reception','Single packet'],j==0);highlight(a)
  for k,m in enumerate(ms):
   a.barh(k,100,.43,facecolor=A,edgecolor=L,lw=.6)
   a.barh(k,v[m],.43,facecolor=colors[k]+'2b',edgecolor=colors[k],hatch='///' if m==FTC else None,lw=.96)
   a.text(101.7,k,f'{v[m]:.2f}',fontsize=8.8,ha='left',va='center',color=colors[k],weight='bold'if m==FTC else'normal')
  a.axvline(100,color=G,lw=.62,ls=(0,(3,2)));a.set_xticks([0,25,50,75,100]);a.set_xlim(0,124);a.set_xlabel('Share of method total (%)');axis_label(a,label)
 export(f,'R02-Overlap')
def outcomes():
 w=read('shared_totals');w=w.query("panel=='balanced' and task=='all' and model!='all'").set_index(['model','method'])
 ii=np.arange(6)
 f=canvas(2.50)
 for j,(metric,title,lim,xt) in enumerate([('parameter_degradation','Error increase',14,[0,4,8,12]),('task_degradation','Accuracy drop',5.55,[0,1,2,3,4,5]),('peak_drop','Largest drop',2.85,[0,1,2])]):
  a=panel(f,.141+.300*j,.198,.241,.60)
  rows(a,tick,j==0);highlight(a);a.axhspan(4.53,5.5,lw=0,color=A,zorder=0)
  for i,m in enumerate(sym):
   p,q=w.loc[('q15',m),metric],w.loc[('q30',m),metric]
   a.hlines(i-.16,0,p,color=ink(m),alpha=.65,lw=1.)
   a.hlines(i+.16,0,q,color=ink(m),alpha=.65,ls='--',lw=1.)
   for v,y,mk,fill in [(p,i-.16,'o',True),(q,i+.16,'s',False)]:
    col=ink(m)
    a.plot(v,y,marker=mk,ms=3.9,mew=.87,mec=col,mfc=col if fill else 'white',ls='none',clip_on=False)
  a.set_xlim(-.04*lim,lim);a.set_xticks(xt)
  a.set_xlabel('Client cases (%)'if j<2 else'Accuracy (pp)')
  axis_label(a,'('+chr(97+j)+') '+title)
 key(f,[marker(S,'o','1.5B',True,'-'),marker(S,'s','3B',False,'--')],2,.991)
 export(f,'R03-Endpoints')
 f=canvas(2.61)
 rm=read('shared_paired').query("method=='baseline' and panel=='balanced' and task=='all'")
 for j,(label,series) in enumerate([('Mean','client_acc'),('Worst client','min_acc'),('Lower decile','tail_acc')]):
  a=panel(f,.142+.292*j,.205,.240,.60,zero=True)
  rows(a,tick[1:],j==0);highlight(a)
  for pos,m in enumerate(sym[1:]):
   col=ink(m)
   if m==FTC:cur=rm[rm.outcome==series].copy()
   else:
    # Mutually paired bootstrap at seed level wrt original.
    z=read('shared_seed').query("panel=='balanced'")
    # Average tasks and traces within the same training seed.
    z=z.groupby(['model','method','seed'])[series].mean().unstack('method')
    from review_tails import pct_ci
    cur=[]
    for k in X:
     dif=(z.loc[k][m]-z.loc[k].baseline).values
     lo,hi=pct_ci(dif);cur.append(dict(model=k,diff=dif.mean(),low=lo,high=hi))
    cur=pd.DataFrame(cur)
   for h,sz in enumerate(X):
    r=one(cur[cur.model==sz])
    band(a,np.array([r['diff']]),np.array([pos-.12+h*.24]),np.array([r.low]),np.array([r.high]),col,'os'[h],h==0)
  a.set_xlabel('Accuracy change (pp)');axis_label(a,'('+chr(97+j)+') '+label)
  a.margins(x=.10);a.xaxis.set_major_locator(plt.MaxNLocator(nbins=4))
 key(f,[marker(S,'o','1.5B'),marker(S,'s','3B',False)],2,.999)
 export(f,'R04-Tail')
def sensitivity():
 w=read('shared_totals').query("task=='all'").set_index(['panel','model','method'])
 f=canvas(2.43)
 ms=['mean','full','singleton',loc,FTC]
 for j,(part,title) in enumerate([('balanced','Original shards'),('common','Common test set'),('skew','Label skew')]):
  a=panel(f,.143+.292*j,.21,.25,.59)
  rows(a,tick[1:],j==0);highlight(a)
  x=np.arange(5)
  for y,m in enumerate(ms):
   for i,sz in enumerate(X):
    v=w.loc[(part,sz,m)].task_degradation
    a.barh(y-.155+i*.31,v,height=.275,edgecolor=ink(m),facecolor=(ink(m)+'BC')if i==0 else'white',hatch=None if i==0 else '////',lw=.72)
    a.text(v+.034*(6.8 if j!=1 else 42),y-.155+i*.31,f'{v:.2f}',color=ink(m),ha='left',va='center',fontsize=8.1)
  xmax=max(w.loc[(part,sz,m),'task_degradation']for sz in X for m in ms)
  a.set_xlim(0,xmax*1.40);a.set_xlabel('Accuracy drops (%)')
  a.set_xticks([0,10,20,30,40] if j==1 else [0,2,4,6])
  axis_label(a,'('+chr(97+j)+') '+title)
 key(f,[Patch(facecolor=S,edgecolor=S,label='1.5B'),Patch(facecolor='white',edgecolor=S,hatch='////',label='3B')],2,.995)
 export(f,'R05-Sampling')
 f=canvas(2.32);w=read('shared_paired').query("task=='all' and outcome=='task_degradation'")
 for j,sz in enumerate(X):
  a=panel(f,.148+.442*j,.218,.378,.59,zero=True)
  sl=w[w.model==sz]
  for h,(part,col,s) in enumerate([('balanced',C,'o'),('common',C,'s'),('skew',C,'^')]):
   vals=sl[sl.panel==part].set_index('method').loc[['mean','full','singleton',loc]]
   band(a,vals['diff'].to_numpy(),np.arange(4)+.235*(h-1),vals.low.to_numpy(),vals.high.to_numpy(),col,s,h==0)
  rows(a,tick[1:5],j==0)
  a.set_xlabel('Change in drop rate (pp)');axis_label(a,'('+chr(97+j)+') '+sizes[j])
  a.set_xlim(-20.2,1.6);a.set_xticks([-20,-15,-10,-5,0])
 key(f,[marker(C,'o','Original shards'),marker(C,'s','Common test set',False),marker(C,'^','Label skew',False)],3,.997)
 export(f,'R06-Paired')

if __name__=='__main__':protection();outcomes();sensitivity()
