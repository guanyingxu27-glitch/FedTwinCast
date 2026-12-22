"""Descriptive cross-metric results for the two locked equal-search cohorts.
A paired run is a model, task and training seed, not an independent data set.
Use held-out scores only; never write training configuration or choose a step size.
"""
from pathlib import Path
import numpy as np,pandas as pd,itertools,argparse
from review_seed_order import external,internal
fields=['acc','f1','ce']
def positive(x):
 # Accuracy/F1 are in percentage points; CE uses natural logarithms.
 return x>1.e-10
def generate(base):
 draws=np.array(list(itertools.product(range(6),repeat=6)),np.int8)
 mult=np.stack([(draws==i).sum(1)for i in range(6)],1)/6
 assert mult.shape==(46656,6)
 assert np.allclose(mult.sum(1),1.)
 # Repeated draws can share a count vector. Retain their frequencies.
 pats,weights=np.unique(mult,axis=0,return_counts=True)
 assert len(pats)==462 and weights.sum()==6**6
 obs=[];score=[];pal=['wider','repeat']
 old=pd.read_csv(base/'seed_peers.csv')
 cv=pd.read_csv(base/'repeat_comparisons.csv')
 for panel in pal:
  frame=pd.read_csv(base/(panel+'_seeds.csv'))
  assert len(frame)==720 and set(frame.method)==set(external+internal)
  for cell,z in frame.groupby(['model','task','head']):
   g=dict(panel=panel,model=cell[0],task=cell[1],head=cell[2])
   seeds=sorted(z.seed.unique());assert seeds==list(range(62301,62307)if panel=='repeat' else range(62001,62007))
   v=z.set_index(['method','seed'])[fields].sort_index();assert v.index.is_unique
   def values(m):
    a=v.loc[m];assert list(a.index)==seeds
    return a.to_numpy()*[1.,1.,-1.]
   outside=np.stack([values(m)for m in external])
   full=values('right')
   assert outside.shape==(6,6,3)
   for m in internal:
    ours=values(m);ch=ours-outside.max(0);wide=np.minimum(ch,ours-full)
    if m=='right':wide=ch
    for n,a,b in zip(seeds,ch,wide):
     obs.append(dict(**g,method=m,seed=n,accuracy=a[0],macro=a[1],loss=a[2],joint=int(positive(a).all()),jointB=int(positive(b).all())))
    center=ours.mean(0)-outside.mean(1).max(0)
    boots=pats@ours-(pats@outside).max(0)
    assert boots.shape==(462,3)
    for j,stat in enumerate(fields):
     ord0=boots[:,j].argsort();cdf=weights[ord0].cumsum()
     lo,hi=boots[ord0[np.searchsorted(cdf,np.array([.025,.975])*weights.sum())],j]
     row=dict(**g,method=m,metric=stat,gap=center[j],lo=lo,hi=hi)
     if panel=='repeat':
      a=cv.loc[(cv.model==cell[0])&(cv.task==cell[1])&(cv['head']==cell[2])&(cv.method==m)&(cv.metric==stat)]
      assert len(a)==1
      np.testing.assert_allclose(a[['gap','gap_lo','gap_hi']].values[0],[center[j],lo,hi],atol=1e-9)
     score.append(row)
 f=pd.DataFrame(obs);u=pd.DataFrame(score)
 assert len(f)==576 and len(u)==288 and f.jointB.le(f.joint).all()
 keys=['panel','model','task','head','method','seed']
 a=f.merge(old[old.panel.isin(pal)],on=keys,validate='one_to_one')
 assert len(a)==len(f)
 np.testing.assert_allclose(a[['accuracy','macro','loss']],a[['point_delta','f1_gap','ce_reduction']],atol=1e-10)
 assert np.array_equal(positive(a[['accuracy','macro','loss']]).all(axis=1).astype(int),a.joint)
 for n,t in [('joint_seed',f),('joint_intervals',u)]:
  out=base/(n+'.csv')
  assert out.resolve()==out and out.parent==base
  t.to_csv(out,index=False,encoding='utf-8-sig')
 print(f.loc[f['head']=='multi'].groupby(['panel','method'])[['joint','jointB']].sum())
 print(u.loc[(u['head']=='multi')&(u.method=='shaped')].groupby(['panel','metric']).gap.mean())
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('tables',type=Path,nargs='?',default=Path(__file__).resolve().parent/'tables/review')
 generate(p.parse_args().tables.resolve())
