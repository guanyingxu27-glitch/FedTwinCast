if not __debug__:raise SystemExit('Run with assertions enabled')
import os,sys,string,itertools,math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.ticker as tk
import numpy as np,pandas as pd
root=Path(__file__).resolve().parents[1];tab=root/'tables';figdir=root/'plots'
figdir.mkdir(exist_ok=True)
F='Times New Roman'
try:fm.findfont(F,fallback_to_default=False)
except ValueError:
 if '--alternative-font'not in sys.argv:raise
 F='Liberation Serif'
A='#204786';L='#14766D';O='#9F620D';G='#546578';R='#B23D50';P='#72579F'
INK='#15273A';LABEL='#375266';GRID='#CED8E3';HL='#EDF3FA'
plt.rcParams.update({'font.family':F,'font.size':9.0,'axes.labelsize':9.3,'axes.titlesize':9.9,
  'axes.titleweight':'bold','axes.labelpad':2.8,'xtick.labelsize':8.4,'ytick.labelsize':8.5,
  'axes.titlepad':4.2,'ytick.major.width':.62,'xtick.major.width':.62,'ytick.major.size':2.4,'xtick.major.size':2.4,
  'xtick.major.pad':2.2,'ytick.major.pad':2.5,'legend.fontsize':9,'axes.linewidth':.6,'axes.spines.top':True,
  'axes.spines.right':True,'lines.linewidth':1.12,'pdf.fonttype':42,'ps.fonttype':42,
  'axes.edgecolor':'#344455','text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,
  'svg.fonttype':'none','svg.hashsalt':'ftc-paired','hatch.linewidth':.55,'savefig.facecolor':'white',
  'figure.facecolor':'white','axes.unicode_minus':True,'axes.formatter.useoffset':False})
tasks=['massive','clinc','banking'];titles=['MASSIVE','CLINC150','BANKING77'];sizes=['q15','q30']
ft='FedTwinCast';sg='Single';lp='Local projection';org='Original'
colors={ft:A,sg:O,lp:L,org:G}
def csv(name,**kw):return pd.read_csv(tab/(name+'.csv'),**kw)
def grid(ax,d='y'):
 ax.set_axisbelow(True)
 ax.grid(axis=d,ls=(0,(1.6,2)),color=GRID,lw=.52)
def zero(ax,x=False):
 (ax.axvline if x else ax.axhline)(0,lw=.76,color='#738598',zorder=1.1)
def tick(ax,n=5,integer=False):
 ax.yaxis.set_major_locator(tk.MaxNLocator(nbins=n,integer=integer,min_n_ticks=3))
def fig(rows=1,cols=3,y=2.52):
 f,axes=plt.subplots(rows,cols,figsize=(7.16,y),squeeze=False)
 f.subplots_adjust(left=.092,right=.987,top=1-.47/y,bottom=.42/y,wspace=.30,hspace=.66)
 return f,axes
def key(figure,handles,top=.996,n=None,fontsize=9.1):
 return figure.legend(handles=handles,frameon=False,ncol=n or len(handles),loc='upper center',bbox_to_anchor=(.524,top),
      borderaxespad=.12,fontsize=fontsize,handletextpad=.43,columnspacing=1.55,handlelength=2.45)
def line(label,color,marker='',ls='-',open=False):
 return Line2D([],[],marker=marker,mfc='white'if open else color,ms=4.2,mec=color,lw=1.2,color=color,ls=ls,label=label)
def flush(f,name):
 f.canvas.draw();rr=f.canvas.get_renderer()
 for a in f.axes:
  bb=a.get_tightbbox(rr)
  assert bb.xmin>=0 and bb.ymin>=0 and bb.ymax<=f.bbox.ymax+.1 and bb.xmax<=f.bbox.xmax+.3,(name,bb,f.bbox)
 for legend in f.legends:
  bb=legend.get_window_extent(rr)
  assert bb.xmin>=0 and bb.xmax<=f.bbox.xmax and bb.ymax<=f.bbox.ymax
 save=figdir/name
 f.savefig(save.with_suffix('.pdf'),metadata={'Creator':'FedTwinCast authors','CreationDate':None,'ModDate':None})
 if '--proof' not in sys.argv:
  f.savefig(save.with_suffix('.svg'),metadata={'Date':None})
  f.savefig(save.with_suffix('.png'),dpi=600)
 plt.close(f)
 print('rendered',name,flush=True)
def endpoint():
 d=csv('table4_by_release');b=pd.read_csv(tab/'table4_by_packet_log.csv.gz')
 f,ax=fig(2,3,4.08)
 f.subplots_adjust(hspace=.72,wspace=.34,left=.098,top=.878,bottom=.10,right=.985)
 key(f,[line('FedTwinCast',A,'o'),line('Local projection',L,'s','--',True),Patch(facecolor=HL,edgecolor='#B7CCE2',label='FedTwinCast active')])
 u=[];weights=np.eye(6)[np.array(list(itertools.product(range(6),repeat=6)))].mean(1)
 for k,(task,title)in enumerate(zip(tasks,titles)):
  dd=d[d.task==task].pivot(index='version',columns='method',values='correct')
  a=ax[0,k];a.set_title('('+string.ascii_lowercase[k]+') '+title);grid(a)
  a.axvspan(13.5,24.65,fc=HL,ec='none',zorder=0)
  zero(a);a.axvline(13.5,ls=':',lw=.78,color=G)
  for method,col,m,ls in [('local_projection',L,'s','--'),('fedtwincast',A,'o','-')]:
   y=(dd[method]-dd.baseline).cumsum()
   a.plot(y.index,y,color=col,marker=m,ms=3.1 if m=='o'else 3.0,markeredgewidth=.77,mfc=col if m=='o'else 'white',ls=ls,zorder=2.1)
  tick(a,4,True);a.margins(y=.12);a.set(xlim=(.38,24.62),xticks=[1,4,8,12,16,20,24],xlabel='Broadcast index')
  if k==0:a.set_ylabel('Cumulative gain vs. original')
  x=b[b.task.eq(task)&b.version.ge(14)].groupby(['seed','version','method']).accuracy.mean().unstack()
  x=(x.fedtwincast-x.local_projection).unstack().values
  x=np.column_stack([x,x.mean(1)])
  low,high=np.percentile(weights@x,[2.5,97.5],axis=0);y=x.mean(0)
  a=ax[1,k];grid(a);zero(a)
  a.set_title('('+string.ascii_lowercase[k+3]+') '+title)
  a.axvspan(24.78,26.9,color=HL,zorder=0)
  for i,v in enumerate([*range(14,25),26]):
   c=A
   a.plot([v,v],[low[i],high[i]],lw=1,color=c)
   for e0 in [high[i],low[i]]:a.plot([v-.18,v+.18],[e0,e0],lw=.72,color=c)
   a.scatter(v,y[i],marker='D'if v==26 else 'o',s=18 if v==26 else 14,facecolor=c if v in [24,26] else 'white',lw=.9,edgecolor=c,zorder=2.4)
   u.append(dict(task=task,version=str(v)if v!=26 else 'mean14to24',estimate=y[i],lo=low[i],hi=high[i]))
  tick(a,4);a.margins(y=.15)
  a.set(xlim=(13.32,26.95),xticks=[14,16,18,20,22,24,26],xticklabels=['14','16','18','20','22','24','Avg.'],xlabel='Broadcast index')
  if k==0:a.set_ylabel('Accuracy gap (pp)')
 f.text(.539,.468,'FedTwinCast minus Local projection (95% paired intervals)',ha='center',size=9.2,color=INK)
 pd.DataFrame(u).to_csv(tab/'short_by_release_ci.csv',index=False,float_format='%.12g')
 flush(f,'01-broadcast-endpoint')
if __name__=='__main__' and 'endpoint' in sys.argv:endpoint()
