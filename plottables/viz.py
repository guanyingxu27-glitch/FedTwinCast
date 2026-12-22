"""FedTwinCast figure source. Run with Python 3, Matplotlib + NumPy, Times New Roman.
Reads only verified tabulations. Axes in pt at IEEE width; no fitted smoothing.
Every point is logged with a direct key into the corresponding CSV.
"""
from pathlib import Path
import os,csv,math,sys,json,hashlib
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import matplotlib.pyplot as plt
import numpy as np
HERE=Path(__file__).resolve().parent
DATA=Path(os.environ.get('FTC_TABLES',HERE/'tables'/'readout'))
OUT=Path(os.environ.get('FTC_FIGURES',HERE/'figures'/'readout'))
if not DATA.is_dir():raise FileNotFoundError('Set FTC_TABLES to the verified readout tables directory')
if DATA.resolve()==OUT.resolve():raise ValueError('Use distinct figure and table paths')
OUT.mkdir(parents=True,exist_ok=True)
FONT='Times New Roman'
fm.findfont(fm.FontProperties(family=FONT),fallback_to_default=False)
matplotlib.rcParams.update({
 'font.family':FONT,'font.size':9,'axes.titlesize':9.7,'axes.labelsize':9.3,
 'xtick.labelsize':8.5,'ytick.labelsize':8.5,'axes.labelpad':2.5,
 'axes.edgecolor':'#17191e','axes.linewidth':.72,'axes.axisbelow':True,
 'xtick.direction':'out','ytick.direction':'out','xtick.major.pad':2,'ytick.major.pad':2.1,
 'xtick.major.size':2.4,'ytick.major.size':2.4,'xtick.major.width':.68,'ytick.major.width':.68,
 'figure.facecolor':'white','axes.facecolor':'white','figure.dpi':130,
 'legend.frameon':False,'legend.fontsize':9,'legend.handletextpad':.38,'legend.columnspacing':1.55,
 'lines.solid_capstyle':'round','lines.dash_capstyle':'butt',
 'pdf.fonttype':42,'ps.fonttype':42,'pdf.compression':6,'svg.fonttype':'none','svg.hashsalt':'R190-FedTwinCast',
 'axes.unicode_minus':True,'hatch.linewidth':.47,'text.color':'#111318',
 'xtick.color':'#16181c','ytick.color':'#16181c','mathtext.fontset':'stix',
})
jobs=['massive','clinc','banking']
task_labels=['MASSIVE 1.1','CLINC150','BANKING77']
FTC='#204786'
# line ink, marker, dash, named method, column fill, column texture
K={
 'fedtwincast':(FTC,'o','-','FedTwinCast',FTC,''),
 'baseline':('#5C6574','x',(0,(4,2)),'Original gain','#D9DEE7','..'),
 'local_projection':('#227976','s',(0,(3.6,1.45)),'Local projection','#ACD3CC','////'),
 'mean':('#AB546B','^',(0,(5,1.5,1,1.5)),'Group mean','#E4B7C8','\\\\'),
 'singleton':('#946C2D','v',(0,(2,1.5)),'Single packet','#F0D5AE','oo'),
 'full':('#7852A5','D',(0,(4.2,1.4)),'Full reception','#C8BCDE','..'),
 'unpaid':('#995367','^',(0,(4.2,1.6)),'No prepayment','#ECDAE2','//'),
 'limit':('#545E6C',None,(0,(1.5,1.35)),'History budget','#E3E6EC',''),
 'svd_rs':('#6F5AA1','^','-','Low-rank + RS','#C1B4DD','\\\\\\'),
 'mtdc_rs':('#AA506B','D',(0,(4,1.5)),'MTDC + RS','#E1AFBF','xx'),
 'tq_mse':('#AA672C','v',(0,(2.8,1.5)),'TurboQuant','#F2D5AC','..'),
 'right':('#515D70','s',(0,(4,1.3)),'Full right factor','#D1D7DF','...'),
 'fedex':('#7959A8','^',(0,(4,1.4)),'FedEx-LoRA','#D0C3E3','\\\\'),
 'fedotab':('#AC5069','s',(0,(4,1.3,1,1.3)),'FedOTAB','#E7B7C6','///'),
 'fedsb':('#AD702D','D',(0,(1.45,1.15)),'Fed-SB','#F0D2A8','..'),
 'ffa':('#26776F','^',(0,(4,1.8)),'FFA-LoRA','#C7E3DA','///'),
 'avg':('#7E6996','s',(0,(3.5,1.5,1.1,1.5)),'Factor averaging','#CAC2DF','xx'),
 'flex':('#9E536A','v',(0,(1.6,1.2)),'FlexLoRA','#E7C1CC','\\\\'),
 'rot':('#A75C2E','D',(0,(6,1.3)),'FedRot-LoRA','#F6DAC5','..'),
 'trained':('#95506F','^',(0,(3,1.4)),'Training from the copy','#E2B0C3','//')
}
assert sum(v[0]==FTC for v in K.values())==1
log=[];CACHE={}
def query(file,**fields):
 if file not in CACHE:
  with (DATA/(file+'.csv')).open(encoding='utf-8-sig',newline='') as f:CACHE[file]=list(csv.DictReader(f))
 found=[r for r in CACHE[file] if all(r[k]==str(v) for k,v in fields.items())]
 assert found,(file,fields)
 return found

# Consistent family of marks for all methods in manuscript, supplement & data sheets.
K.update({
 'right':('#414C60','s',(0,(4,1.45)),'Full B','#D2D8E0','...'),
 'avg':('#817F8F','x',(0,(2.1,1.1)),'Factor avg.','#D5D1DC','xx'),
 'ffa':('#167C77','^',(0,(4.2,1.0)),'FFA-LoRA','#B3DDD4','///'),
 'flex':('#7556A4','v',(0,(1.45,1.2)),'FlexLoRA','#CFC1DF','\\\\'),
 'fedex':('#AB4C68','D',(0,(4.6,1.5,1.05,1.5)),'FedEx-LoRA','#E6BACE','///'),
 'rot':('#9F671E','p',(0,(6,2.0)),'FedRot-LoRA','#F4D6A6','..'),
 'fedotab':('#427592','P',(0,(2.75,1,1,1)),'FedOTAB','#BCD6E6','++'),
 'fedsb':('#925542','h',(0,(4.9,1.35)),'Fed-SB','#E8C4B2','--'),
})
assert sum(v[0]==FTC for v in K.values())==1
W=7.16
METH=['avg','ffa','flex','rot','fedex','fedotab','fedsb','right','fedtwincast']
MODELS=['q15','q30']
MLAB=['1.5B','3B']
RULES=['baseline','mean','full','singleton','fedtwincast']
DNAME=['Original','Mean','Full','Single','FedTwinCast']
BLACK='#242830'
GRID='#9BA5B1'
GREY='#566372'
PURPLE='#7556A4'
WINE='#A4425C'
ORANGE='#AD601F'
TEAL='#18776F'
INK=K['fedtwincast'][0]
def figure(h):
 return plt.figure(figsize=(W,h),dpi=180,facecolor='white')
def axis(f,x0,x1,y0,y1,grid='y'):
 # x and y in inches from bottom left
 h=f.get_size_inches()[1]
 ax=f.add_axes((x0/W,y0/h,(x1-x0)/W,(y1-y0)/h))
 if grid:ax.grid(axis=grid,c=GRID,lw=.45,dashes=(1.25,2.2),alpha=.80)
 for spine in ax.spines.values():spine.set_zorder(1.75)
 return ax
def marker(m,idx=0,step=1):
 c,mark,ls=K[m][:3]
 isours=m=='fedtwincast'
 return dict(c=c,lw=1.25 if isours else .82,ls=ls,marker=mark,ms=3.5 if isours else 3.32,
             markerfacecolor=c if isours or mark in ['x','P'] else 'white',
             markeredgewidth=.7 if isours else .79,markeredgecolor=c,zorder=5 if isours else 3,markevery=(idx,step))
def bar(m):
 return dict(facecolor=K[m][4],edgecolor=K[m][0] if m!='fedtwincast' else '#173667',hatch=K[m][5],lw=.64,zorder=3)
def textfig(f,x,y,label,fs=9.4,**kwargs):
 return f.text(x/W,y/f.get_size_inches()[1],label,ha='center',va='center',fontsize=fs,**kwargs)
def legend(f,items,x,y,fontsize=8.8,handle=1.65,cols=None,sep=1.,**kw):
 return f.legend([i[0] for i in items],[i[1] for i in items],fontsize=fontsize,
    loc='center',bbox_to_anchor=(x/W,y/f.get_size_inches()[1]),handlelength=handle,
    handletextpad=.36,ncol=(len(items) if cols is None else cols),columnspacing=sep,handleheight=.74,
    borderaxespad=0,borderpad=0,frameon=False,labelspacing=.25,**kw)
def cap(f,j,x,labels,y=.081,fs=9.45):
 return textfig(f,x,y,'('+chr(97+j)+') '+labels[j],fs)
def one(name,**filters):
 v=query(name,**filters);assert len(v)==1,(name,filters,len(v));return v[0]
def point(panel,method,source,row,x,y,lo='',hi='',color=None,note='',xkey='',ykey=''):
 src=(source if source.endswith('.csv') else source+'.csv')
 assert not isinstance(row,(int,str)),row
 if isinstance(row,dict):rows=[row]
 else:rows=list(row)
 rs=src[:-4]
 if rs not in CACHE:query(rs)
 index=IND.setdefault(rs,{})
 if not index:index.update({id(v):k+2 for k,v in enumerate(CACHE[rs])})
 assert rows
 lines=','.join(str(index[id(v)]) for v in rows)
 if color is None:color=K[method][0]
 log.append(dict(panel=panel,series=method,x=x,y=y,lower=lo,upper=hi,source=src,lines=lines,x_key=xkey,y_key=ykey,color=color,note=note))
IND={}
def data(ax,panel,method,source,rows,x,y,lo=None,hi=None,scale=1.,color=None,note='',xoff=0.):
 n=len(rows)
 xa=np.asarray([float(v[x])+xoff for v in rows]);ya=np.asarray([float(v[y])*scale for v in rows])
 assert np.all(np.isfinite(xa)) and np.all(np.isfinite(ya))
 error=np.zeros((2,n))
 for k,r in enumerate(rows):
  l=h=''
  if lo:
   l,h=sorted([float(r[lo])*scale,float(r[hi])*scale])
   error[:,k]=ya[k]-l,h-ya[k]
  point(panel,method,source,r,xa[k],ya[k],l,h,color,note,x,y)
 return xa,ya,error
def verify(f,name):
 from matplotlib.text import Text
 f.canvas.draw()
 renderer=f.canvas.get_renderer();w,h=f.bbox.width,f.bbox.height
 incl=set(f.texts)|{t for lg in f.legends for t in lg.get_texts()}
 for a in f.axes:
  incl.update([a.xaxis.label,a.yaxis.label,a.title,*a.texts])
  for ax in (a.xaxis,a.yaxis):
   for tk in ax.get_major_ticks():
    lo,hi=sorted(ax.get_view_interval())
    if lo-1e-7<=tk.get_loc()<=hi+1e-7:incl.update([tk.label1,tk.label2])
 boxes=[];errors=[]
 for txt in incl:
  if not txt.get_visible() or not txt.get_text():continue
  b=txt.get_window_extent(renderer);x0,y0,x1,y1=b.extents
  if x0<-.2 or x1>w+.2 or y0<-.2 or y1>h+.2:errors.append(('edge',txt.get_text(),x0,y0,x1,y1,w,h))
  for tok,old in boxes:
   if min(old.x1,x1)-max(old.x0,x0)>.35 and min(old.y1,y1)-max(old.y0,y0)>.35:
    errors.append(('collision',str(tok),txt.get_text(),(old.x0,old.y0),(x0,y0)))
  boxes.append((txt.get_text(),b))
 if errors:print('REVIEW',name,errors[:6])
 if not os.getenv('DRAFT'):assert not errors,(name,errors[:4])
 return len(boxes)
def finish(f,name):
 texts=verify(f,name)
 for ext,dpi in [('pdf',720),('svg',720),('png',720)]:
  if os.getenv('DRAFT') and ext!='pdf':continue
  opts=dict(format=ext,dpi=dpi,facecolor='white')
  if ext=='pdf':opts['metadata']=dict(Title='FedTwinCast | '+name,Creator='TMC empirical evaluation',CreationDate=None,ModDate=None)
  if ext=='svg':opts['metadata']=dict(Date=None)
  f.savefig(OUT/(name+'.'+ext),**opts)
 assert log
 target=OUT/(name+'.csv')
 with target.open('w',encoding='utf-8-sig',newline='') as g:
  dw=csv.DictWriter(g,fieldnames=list(log[0]));dw.writeheader();dw.writerows(log)
 print(name,len(log),'values',texts,'labels')
 plt.close(f);log.clear()
