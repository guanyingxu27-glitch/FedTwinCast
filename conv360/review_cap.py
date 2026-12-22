"""Reconcile the 18 settings and the inner-family affordability contrasts.
Sensitivity over the original six paired seeds conditional on the held-out request panels.
"""
from review_measures import *
def tab(n):return pd.read_csv(RF/(n+'.csv'))
def spread(a,keys):
 assert len(a)==6 and a.shape[1]==len(keys)
 z=a.mean(axis=0);pick=int(np.argmax(z[1:]))+1
 weights6,mass=weights(6);values=weights6@a
 point=values[:,0]-values[:,1:].max(axis=1)
 ix=point.argsort();ct=mass[ix].cumsum()
 lo,hi=point[ix[np.searchsorted(ct,np.array([.025,.975])*ct[-1])]]
 return dict(peer=keys[pick],baseline=z[pick],trial=z[0],change=z[0]-z[pick],lo=lo,hi=hi)
def check():
 d=tab('delivery_seeds').query("band=='wide'").copy()
 e=tab('delivery_envelope').query("band=='wide'")
 assert len(d)==1368 and not d.duplicated(GROUP+['method']).any()
 a=tab('cap_runs')
 a=a[a.method.isin(['right','fedtwincast','low'])].copy()
 assert len(a)==108
 a=a.rename(columns={'test_acc':'acc','test_f1':'f1','test_ce':'ce'}).assign(cohort='initial',band='wide')
 frame=pd.concat([d,a[d.columns.intersection(a.columns)]])
 assert len(frame)==1476 and not frame.duplicated(GROUP+['method']).any()
 assert np.array_equal(frame.total,frame.init+frame.up+frame.down+frame.ack)
 assert (frame.cap>=frame.total).all()
 assert frame.groupby(['model','task']).cap.nunique().max()==1
 assert set(a[a.method=='right']['round'])=={4}and set(a[a.method=='fedtwincast']['round'])=={5}
 e0=frame[frame.method.isin(['low','shaped'])]
 assert (e0.cap==e0.total).all()and (e0['round']==360).all()
 z=pd.read_csv(RT/'locked_curves.csv')
 y=e0[e0.cohort=='initial'].merge(z[z['round']==360],on=GROUP+['method'],validate='one_to_one',suffixes=('','_check'))
 assert len(y)==72
 for u,v in [('acc','accuracy'),('total','total_B'),('rate','rate0'),('f1','f1_check')]:
  np.testing.assert_allclose(y[u],y[v],rtol=0,atol=1e-10)
 core=['right','fedtwincast','low','shaped']
 widths=[m+str(num)for m in external for num in (32,16,4)]
 trials=[];occasions=[];pairs=[]
 for (h,q,t),v in frame.groupby(['cohort','model','task']):
  key=dict(cohort=h,model=q,task=t)
  assert v.seed.nunique()==6 and set(v.method)==set(widths+(core if h=='initial'else ['shaped']))
  exp=e[(e.model==q)&(e.task==t)&(e.cohort==h)].iloc[0]
  for m in core if h=='initial'else ['shaped']:
   for metric,field,sign in [('acc','margin',1),('f1','f1_gap',1),('ce','loss_gap',-1)]:
    val=v.pivot(index='seed',columns='method',values=metric).sort_index()
    cols=[m]+widths
    w=spread(val[cols].values*sign,cols)
    trials.append(dict(**key,method=m,metric=metric,cap=int(v.cap.iloc[0]),**w))
    if m=='shaped':assert abs(w['change']-sign*exp[field])<1e-9
  if h=='initial':
   for start,end in zip(core,core[1:]):
    for seed,part in v.groupby('seed'):
     part=part.set_index('method')
     x=part.loc[start];y=part.loc[end]
     pairs.append(dict(**key,origin=start,target=end,seed=seed,acc=y.acc-x.acc,f1=y.f1-x.f1,
      ce=y.ce-x.ce,used=y.total-x.total,additional=y['round']-x['round']))
  for name,p in v.groupby('method'):
   assert len(p)==6
   occasions.append(dict(**key,method=name,cap=p.cap.mean(),min_round=p['round'].min(),max_round=p['round'].max(),
    total=p.total.mean(),setup=p.init.mean(),up=p.up.mean(),down=p.down.mean(),ack=p.ack.mean(),acc=p.acc.mean(),f1=p.f1.mean(),ce=p.ce.mean()))
 u=save(pd.DataFrame(occasions),'cap_ledger')
 rec=save(pd.DataFrame(trials),'cap_envelope')
 a=save(pd.DataFrame(pairs),'cap_changes')
 names=['acc','f1','ce','used','additional']
 v=dsummary(a,['model','task','origin','target'],names)
 save(v,'cap_shift')
 p=a.groupby(['origin','target','seed'],as_index=False)[names].mean()
 out=save(dsummary(p,['origin','target'],names),'cap_steps')
 print('cost matched',len(frame))
 print(out[['origin','target','acc','acc_lo','acc_hi','additional']].round(4).to_string(index=False))
 print(rec[rec.metric=='acc'].groupby(['cohort','method']).change.mean())
if __name__=='__main__':check()
