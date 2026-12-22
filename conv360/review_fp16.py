"""Audit tracked zero-scale events. Never treat an absent diagnostic as a zero count."""
import numpy as np,pandas as pd,hashlib
from pathlib import Path
Z=Path(__file__).resolve().parent
R=Z/'results'
T=Z/'tables/review'
def run():
 rows=[]
 for group,file in [('seven_dev','wider_validation'),('seven_eval','wider_seeds'),('new_eval','repeat_seeds')]:
  v=pd.read_csv(T/(file+'.csv'))
  v=v[(v['head']=='single')&v.method.isin(['low','shaped'])]
  assert len(v)==(504 if group=='seven_dev'else 72)
  for p in v.itertuples():
   filename,digest=(p.validation,p.digest)if group=='seven_dev'else(p.heldout,p.sha)
   source=R/filename
   assert source.resolve()==source and R in source.parents and hashlib.sha256(source.read_bytes()).hexdigest()==digest
   who=dict(group=group,model=p.model,task=p.task,seed=p.seed,method=p.method,rate=p.rate,sha=digest)
   with np.load(source,allow_pickle=False)as a:
    if 'zero_groups'not in a.files:
     assert 'small_groups'not in a.files
     rows.append(dict(**who,tracking='unlogged',event='unknown'))
     continue
    t=a['zero_groups'];assert t.ndim==2 and t.shape[1]==2 and np.isfinite(t).all()
    assert np.all((t[:,0]>=1)&(t[:,0]<=360)&(t[:,1]>0))
    if 'small_groups'in a.files:
     u=a['small_groups']
     assert u.ndim==2 and u.shape[1]==4 and np.isfinite(u).all()
     assert np.all((u[:,0]>=1)&(u[:,0]<=360)&(u[:,2]>0)&(u[:,-1]>0)&(u[:,-1]<2**-25))
     form='zero_or_tiny'
    else:
     form='zero_only'
     u=np.empty((0,4))
    rows.append(dict(**who,tracking=form,event='tiny' if len(u)else('zero' if len(t)else 'no_event'),
                     j1_events=len(t),j1_groups=int(t[:,1].sum()),tiny_records=len(u),
                     peak_input=float(np.max(u[:,-1],initial=0))))
 d=pd.DataFrame(rows)
 assert len(d)==648 and not d.duplicated(['group','sha']).any()
 print(d.groupby(['group','model','event']).size().to_string())
 print('diagnostic peak abs coefficient:',d.peak_input.max(),'fp16 midpoint:',2**-25)
 print('unique files',d.sha.nunique())
 d.to_csv(T/'scale_events.csv',encoding='utf-8-sig',index=False)
if __name__=='__main__':run()
