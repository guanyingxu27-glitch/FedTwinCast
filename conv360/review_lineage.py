"""Check the scope of common targets using archived 360-round target digests.
Targets are matched within a link experiment, not imposed across all links.
This reader performs no new model inference or training.
"""
from paired_links import ARMS,get,DATA
import numpy as np,pandas as pd,hashlib,itertools
from pathlib import Path
import json,re
tables=Path(__file__).resolve().parent/'tables/review'
def hh(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def put(data,stem):
 p=tables/(stem+'.csv')
 assert p.resolve()==p and p.parent==tables
 q=p.with_suffix('.incoming')
 data.to_csv(q,encoding='utf-8-sig',index=False,mode='x')
 q.replace(p)
def check():
 rows=[];summary=[]
 for arm,loc in ARMS.items():
  paths=sorted((DATA/loc).glob('*/*/transfer/s*_p??.npz' if arm=='original'else '*/*/s*_p??.npz'))
  assert len(paths)==540
  grouped={}
  for f in paths:
   with get(f) as a:
    k=str(a['model']),str(a['task']),int(a['seed'])
    l=int(a['panel'])
    assert 0<=l<15
    z=a['target']
    assert z.shape==(360,2)and np.array_equal(z[:,0],z[:,1])
    fixed=z[:,0].astype('S64')
    assert all(re.fullmatch(b'[a-f0-9]{64}',s)for s in fixed)
    trials=grouped.setdefault(k,{})
    assert l not in trials
    trials[l]=fixed
    assert a['active'].shape==(360,8) and a['loss'].shape==(360,5,24)
    t=dict(arm=arm,model=k[0],task=k[1],seed=k[2],link=l,n=360,matched=int(np.equal(z[:,0],z[:,1]).sum()),
      seq0=hh(fixed),seq1=hh(z[:,1].astype('S64')),first=fixed[0].decode(),last=fixed[-1].decode(),
      order=hh(a['active'].astype('<i4')),source=json.loads(f.with_suffix('.json').read_text(encoding='utf-8-sig'))['sha'])
    rows.append(t)
  assert len(grouped)==36
  for k,v in sorted(grouped.items()):
   assert sorted(v)==list(range(15))
   x=np.stack([v[i]for i in range(15)])
   n=np.array([np.sum(x[i]!=x[j]) for i,j in itertools.combinations(range(15),2)])
   when=np.flatnonzero((x!=x[0]).any(axis=0))
   summary.append(dict(arm=arm,model=k[0],task=k[1],seed=k[2],n=len(v),
     unique_paths=len(set(hh(tr)for tr in x)),different_pairs=int((n>0).sum()),min_diff=int(n.min()),max_diff=int(n.max()),
     first_change=int(when[0]+1)if len(when)else 0))
 y=pd.DataFrame(rows);g=pd.DataFrame(summary)
 assert len(y)==2160 and len(g)==144 and y.matched.sum()==777600 and y.seq0.equals(y.seq1)
 assert y.groupby(['arm','model','task','seed']).order.nunique().max()==1
 print(g.groupby('arm').agg({'unique_paths':['min','max'],'different_pairs':'sum','first_change':['min','max'],'min_diff':'min'}))
 print('first-round targets split across links',int((g.first_change==1).sum()))
 print(y.groupby('arm').matched.sum().to_dict())
 put(y,'wire_trajectories');put(g,'wire_groups')
if __name__=='__main__':check()
