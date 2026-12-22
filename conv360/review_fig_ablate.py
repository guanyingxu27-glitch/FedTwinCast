"""Paired ablations. A nominal rate is method-specific. A crossed rate is reused across readouts."""
from review_figures import *
def gains():
 t=read('head_effects').query('regime=="fixed"')
 f=canvas(2.88);j=np.arange(len(compare));size=[(0,31,[0,10,20,30]),(0,8,[0,2,4,6,8]),(0,10,[0,2,4,6,8,10])]
 for k,(task,title) in enumerate(zip(TKS,TN)):
  a=panel(f,.155+.285*k,.145,.254,.657);rows(a,display,k==0);highlight(a)
  for n,q in enumerate(X):
   w=t[(t.task==task)&(t.model==q)].set_index('method').loc[compare]
   for a0,a1,col in [(0,7,S),(7,10,C)]:
    sl=slice(a0,a1);u=w.iloc[sl]
    band(a,u.acc,j[sl]+(n-.5)*.38,u.acc_lo,u.acc_hi,col,['o','s'][n],n==0)
  lo,hi,tick=size[k];a.set_xlim(lo,hi);a.set_xticks(tick);axis_label(a,title)
  a.axhline(6.5,color=L,lw=.65)
 key(f,[marker(S,'o','1.5B',True,'none'),marker(S,'s','3B',False,'none'),marker(C,'o','FTC family',True,'none')],3,.995)
 f.text(.566,.012,'Accuracy change with multi-view readout (pp)',ha='center',fontsize=9.5)
 export(f,'R21-Readout')
def axes_effect():
 d=read('head_interactions').query('regime=="fixed"')
 axes=['delivery','uplink','server'];tit=['Ten-packet delivery','Rank-4 upload','Server update']
 f=canvas(2.53)
 for k,v in enumerate(axes):
  a=panel(f,.155+.288*k,.178,.256,.591,zero=True);rows(a,labels,k==0)
  g=aligned(d[d.axis==v]);axis_label(a,tit[k]);a.set_xlim(-1.15,.85);a.set_xticks([-1,-.5,0,.5])
  for n,(r,c)in enumerate([('single',S),('multi',C)]):
   band(a,g[r],np.arange(6)+(n-.5)*.38,g[r+'_lo'],g[r+'_hi'],c,['s','o'][n],n==1)
 key(f,[marker(S,'s','Standard readout',False,'none'),marker(C,'o','Multi-view readout',True,'none')],2,.99)
 f.text(.56,.012,'Paired accuracy change at a fixed step size of 0.004 (pp)',ha='center',fontsize=9.4)
 export(f,'R22-FixedSteps')
def stress():
 t=read('stress_trajectories');assert set(t.method)=={FTC,'right'}
 d=t[(t['head']=='multi')&(t['round']<=60)]
 f=canvas(2.54)
 for n,(v,yl,yr,ticks)in enumerate([('accuracy','Accuracy (%)',(39,82),[40,50,60,70,80]),('ce','Cross-entropy',(.74,2.66),[.8,1.2,1.6,2,2.4])]):
  a=panel(f,.082+.51*n,.20,.392,.64,grid='y')
  for name,color,ls in [('right',S,(0,(3,1.8))),(FTC,C,'-')]:
   for i,rate in enumerate([.002,.004,.008]):
    x=d[(d.method==name)&np.isclose(d.rate,rate)].groupby('round')[v]
    assert (x.size()==6).all()
    mu=x.mean();r=mu.index.to_numpy()
    a.plot(r,mu,color=color,marker=['^','o','s'][i],linestyle=ls,ms=3.7,mew=.74,lw=1.02,
       mfc='white'if name=='right'else color,markevery=(0 if name=='right'else 1,2))
  a.set_xlim(-1,61);a.set_xticks([0,12,24,36,48,60]);a.set_ylim(yr);a.set_yticks(ticks)
  a.set_xlabel('Training round');a.set_ylabel(yl)
 key(f,[Line2D([],[],color=S,ls='--',label='Full B'),Line2D([],[],color=C,label='FedTwinCast')]+[marker(S,s,l,False,'none')for s,l in zip('^os',['0.002','0.004','0.008'])],5,.995)
 export(f,'R23-Early')
def fidelity():
 t=read('delivery_totals');t=aligned(t[(t.method==FTC)&(t.reference=='right')])
 d=read('head_steps').query('head=="multi" and candidate=="fedtwincast" and regime=="fixed"')
 f=canvas(2.47)
 for n,(k,ti,ran,tick)in enumerate([('acc','Accuracy (pp)',(-.15,.224),[-.1,0,.1,.2]),('f1','Macro-F1 (pp)',(-.42,.48),[-.4,-.2,0,.2,.4]),('ce','Cross-entropy',(-.004,.054),[0,.02,.04])]):
  a=panel(f,.159+.284*n,.18,.253,.606,zero=True);rows(a,labels,n==0)
  xx=d[d.metric==k].groupby(['model','task']).change.mean().reindex(cells)
  assert np.isfinite(xx).all()
  band(a,t[k],np.arange(6)-.13,t[k+'_lo'],t[k+'_hi'],C)
  a.plot(xx,np.arange(6)+.2,ls='none',marker='D',mfc='white',ms=4,color=O,mew=.84)
  assert min(t[k+'_lo'].min(),xx.min())>=ran[0]and max(t[k+'_hi'].max(),xx.max())<=ran[1],(k,t[k+'_hi'].max(),t[k+'_lo'].min())
  axis_label(a,ti);a.set_xlim(ran);a.set_xticks(tick)
 key(f,[marker(C,'o','Selected rates, 95% interval'),marker(O,'D','Common rate of 0.004',False,'none')],2,.99)
 f.text(.57,.014,'FedTwinCast minus Full B at round 360',ha='center',fontsize=9.4)
 export(f,'R24-Delivery')
if __name__=='__main__':
 gains();axes_effect();stress();fidelity()
