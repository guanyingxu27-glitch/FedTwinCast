"""Post-hoc repeatability across *paired* training seeds; no new selection.
Compare each setting with all six external procedures on that seed.
Full B is a separate reference. Self-comparisons are excluded. Do not infer statistical dominance from the counts.
"""
from pathlib import Path
import numpy as np,pandas as pd,argparse
external=['fedex','fedotab','fedsb','ffa','flex','rot']
internal=['fedtwincast','low','right','shaped']
tasks={'massive':2883,'banking':3080,'clinc':4500}
ids=['model','task','head','seed']
def evaluate(table,stages):
 results=[]
 for p in stages:
  inputs=pd.read_csv(table/(p+'_seeds.csv'))
  assert len(inputs)==720 and set(inputs.method)==set(external+internal)
  assert not inputs.duplicated(ids+['method']).any()
  assert set(inputs.seed)==set(range(62301,62307) if p=='repeat' else range(62001,62007))
  assert len(inputs.groupby(ids))==72
  for key,d in inputs.groupby(ids,sort=True):
   data=d.set_index('method');assert set(data.index)==set(external+internal)
   n=tasks[key[1]]
   hits=data.acc*n/100;assert abs(hits-hits.round()).max()<1e-8
   acc=hits.round().astype(int)
   b=acc.loc[external]
   best=b.max()
   for m in internal:
    assert np.isfinite(data[['acc','f1','ce']]).all().all()
    out=dict(zip(ids,key));ng=int(acc[m]-best)
    out.update(panel=p,method=m,n=n,correct=acc[m],max_correct=best,
      top_ids='|'.join(b.index[b==best]),extra_correct=ng,point_delta=100*ng/n,
      ahead=int(ng>0),tied=int(ng==0),behind=int(ng<0),
      above_full=int(acc[m]>acc.right),tie_full=int(acc[m]==acc.right),
      lead_including_full=int(acc[m]>max(best,acc.right if m!='right' else -1)),
      win_count=int((acc[m]>b).sum()),tie_count=int((acc[m]==b).sum()),
      ahead_all=int(acc[m]>acc.drop(m).max()),
      f1_gap=data.f1[m]-data.f1.loc[external].max(),
      ce_reduction=data.ce.loc[external].min()-data.ce[m])
    results.append(out)
 group=['panel','model','task','head','method']
 t=pd.DataFrame(results)
 r=t.groupby(group,as_index=False).agg(seeds=('seed','size'),
    hi=('ahead','sum'),eq=('tied','sum'),lo=('behind','sum'),
    hi_full=('lead_including_full','sum'),hi_all=('ahead_all','sum'),
    smallest_gap=('point_delta','min'),largest_gap=('point_delta','max'),
    mean_gap=('point_delta','mean'),fraction_above_full=('above_full','mean'),
    best_f1=('f1_gap',lambda u:int((u>1e-10).sum())),best_ce=('ce_reduction',lambda u:int((u>1e-10).sum())))
 assert len(r)==48*len(stages) and r.seeds.eq(6).all() and (r.hi+r['eq']+r.lo).eq(6).all()
 assert (r.hi>=r.hi_full).all()and(r.hi_full>=r.hi_all).all()
 assert (r[r.method=='right'].hi_full==r[r.method=='right'].hi).all()
 for p in stages:
  rel=pd.read_csv(table/(p+('_comparisons.csv'if p=='repeat'else '_contrasts.csv')))
  if p=='repeat':rel=rel.loc[rel.metric=='acc']
  v=r[r.panel==p].merge(rel,on=group[1:],validate='one_to_one')
  assert len(v)==48 and (v.mean_gap<=v.gap+1e-8).all()
 print(r[r['head']=='multi'].groupby(['panel','method'])[['hi','eq','lo','hi_full','hi_all','best_f1','best_ce']].sum().to_string())
 return t,r
def run(table,first):
 parts=['equal','wider'] if first else ['equal','wider','repeat']
 a,b=evaluate(table,parts)
 if not first:
  for u,n in ((a,'seed_peers'),(b,'seed_counts')):
   dest=table/(n+'.csv')
   assert dest.resolve()==dest and dest.parent==table
   tmp=dest.with_suffix('.incoming')
   u.to_csv(tmp,encoding='utf-8-sig',index=False,mode='x',float_format='%.15g')
   tmp.replace(dest)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--tables',type=Path,default=Path(__file__).resolve().parent/'tables/review')
 p.add_argument('--initial',action='store_true')
 kw=p.parse_args();run(kw.tables.resolve(),kw.initial)
