"""Vector lower row of Fig. 8. All six seeds paired to the original decoder."""
from review_figures import *
from review_tails import pct_ci
def draw():
 f=canvas(1.46)
 u=read('shared_totals').query("task=='all' and panel=='balanced' and model!='all'").set_index(['model','method'])
 v=read('shared_seed').query("panel=='balanced'").groupby(['model','method','seed']).tail_acc.mean().unstack('method')
 rows_out=[]
 for j,(seq,letter,title)in enumerate([('parameter_degradation','d','Error increases (%)'),('task_degradation','e','Accuracy drops (%)'),('tail','f','Lower-decile gain (pp)')]):
  x=[.153,.437,.72][j];w=[.248,.249,.262][j]
  a=panel(f,x,.252,w,.706,'x',j==2)
  rows(a,['Mean','Full','Single','Local proj.','FedTwinCast'],j==0);highlight(a)
  a.axhspan(3.5,4.47,fc=A,zorder=0,lw=0)
  for i,m in enumerate(sym[1:]):
   co=C if m==FTC else T if m==loc else [R,P,O][i]
   tab=[]
   for k,sz in enumerate(X):
    r=u.loc[sz,m];assert r.n==2592
    vals=(v.loc[sz][m]-v.loc[sz].baseline).to_numpy()
    lo,hi=pct_ci(vals);val=vals.mean()
    assert abs(val-r.delta_tail)<1e-9
    tab.append([r.parameter_degradation,r.task_degradation,val][j])
    if j==0:
     rows_out.append(dict(model=sz,task='all',method=m,n=r.n,param_harm=r.param_up,task_harm=r.less,
       param_harm_pct=r.parameter_degradation,task_harm_pct=r.task_degradation,lower_decile_pp=val,lower=lo,upper=hi))
    yy=i+(k-.5)*.376
    if j==2:
     a.hlines(yy,lo,hi,color=co,lw=.85)
     a.vlines([lo,hi],yy-.095,yy+.095,color=co,lw=.7)
    a.plot(tab[-1],yy,ls='none',marker='os'[k],mec=co,mew=.8,mfc=co if not k else 'white',ms=3.6)
  if j==0:a.set_xlim(-.54,13.2);a.set_xticks([0,3,6,9,12])
  if j==1:a.set_xlim(-.245,5.3);a.set_xticks([0,1,2,3,4,5])
  if j==2:a.set_xlim(-.025,.054);a.set_xticks([-.02,0,.02,.04],['−0.02','0','0.02','0.04'])
  a.set_xlabel(f'({letter}) {title}',labelpad=1.2,fontsize=9.6)
 for r in rows_out:
  assert -.025<r['lower']<=r['lower_decile_pp']<=r['upper']<.054 and 0<=r['param_harm_pct']<=13.2 and 0<=r['task_harm_pct']<=5.3
 export(f,'S08-Terminals')
 from review_inventory import save
 save(pd.DataFrame(rows_out),'fig8_lower')
if __name__=='__main__':draw()
