if not __debug__:raise SystemExit('Run with assertions enabled')
import charts as ch
from charts import *
if '--interim' in sys.argv:
 ch.tab=root/'work/diagnostics';ch.figdir=root/'work/figures';ch.figdir.mkdir(exist_ok=True)
d=csv('severity_curve')
d=d[d.window=='full']
q=csv('severity_summary');q=q[q.window=='full']
m=d.loc[d.above>0,'threshold_pp'].max()
end=int(np.ceil((m+.25)/10)*10)
f,ax=fig(1,3,2.56);f.subplots_adjust(left=.081,right=.986,top=.796,bottom=.232,wspace=.415)
key(f,[line(ft,A,'o'),line(sg,O,'^',':',True),line(lp,L,'s','--',True)])
positions=np.array([0,1,2,5,10,20,40,70,100])
positions=positions[positions<=end]
for j,side in enumerate(['loss','gain']):
 a=ax[0,j];grid(a)
 for method,ls,marker,ii in [(sg,':','^',1),(lp,'--','s',2),(ft,'-','o',0)]:
  sl=d[(d.method==method)&(d.side==side)&(d.threshold_pp<=end)]
  x=sl.threshold_pp.to_numpy();y=sl.above.to_numpy();nonzero=np.flatnonzero(y>0)
  u=min(len(y),int(nonzero[-1])+2)
  marks=np.array([[0,1,3,8,16,32,64,120],[2,5,12,24,40,80],[0,4,12,24,40,80,120,140]][ii])
  a.step(np.log1p(x[:u]),np.log10(y[:u]+1),where='post',lw=1.17,ls=ls,color=colors[method],marker=marker,
   ms=3.6,mew=.8,markevery=list(marks[marks<u]),mfc='white' if ii else A,zorder=2.2 if not ii else 2)
 ticks=[0,10,100,1000,10000,100000]
 a.set(xlim=(-.07,np.log1p(end)+.125),xticks=np.log1p(positions),xticklabels=positions,ylim=(-.14,5.16),yticks=np.log10(np.array(ticks)+1),
  yticklabels=['0','10','100','1k','10k','100k'],xlabel='Threshold (pp)')
 if j==0:a.set_ylabel('Client-rounds above')
 a.set_title(['(a) Accuracy loss','(b) Accuracy gain'][j])
a=ax[0,2];grid(a)
i=np.arange(4)
for lab,method,offset in [('f',ft,-.17),('s',sg,0),('l',lp,.17)]:
 p=q[q.method.eq(method)&q.side.eq('loss')].iloc[0]
 a.scatter(i+offset,[p[n] for n in ['worst10','worst1','worst01','mean_max_pp']],marker={'f':'o','l':'s','s':'^'}[lab],
  facecolors=A if lab=='f'else'white',edgecolors=colors[method],s=20,linewidth=.9,zorder=3)
a.set_ylim(0,a.get_ylim()[1]*1.06);tick(a,4)
a.set(xlim=(-.47,3.49),xticks=i,xticklabels=['10%','1%','0.1%','Max'],ylabel='Mean loss (pp)',xlabel='Upper tail within each run')
a.set_title('(c) Loss severity')
flush(f,'07-severity')
