"""Learning-rate range sensitivity. Run as a standalone process.
Import the same Paired class with a separate output directory and signature.
All 7 original choices, test runs and wireless locks are read-only here.
"""
import argparse,json,fcntl,sys,copy
import numpy as np
from pathlib import Path
import viewtrain as vt
if __name__!='__main__':raise RuntimeError('run as script')
SZ,TASK=vt.SZ,vt.TASK
home=vt.EX
original=vt.sealed()
record=json.loads(original.read_text())
assert record['codes']==vt.book() and record['scope']=='held'
chosen=record['choice'];src=vt.book()
nom=copy.deepcopy(vt.PARS['rates'])
idx={}
for m,k in chosen.items():
 rates=nom[m]
 assert len(rates)==len(set(rates))==7 and all(r>0. for r in rates)
 if rates[k]==min(rates):idx[m]=[rates[k]/a for a in (2,4,8)]
 elif rates[k]==max(rates):idx[m]=[rates[k]*a for a in (2,4,8)]
out=vt.DIR/'shared_range'/SZ/TASK
out.mkdir(parents=True,exist_ok=True)
# Single-process namespace. Keep the training and evaluation paths identical.
vt.EX=out
vt.vscope+=('extend_lr.py',)
vt.PARS=copy.deepcopy(vt.PARS)
vt.sealed=lambda:out/'selection.json'
for m in idx:vt.PARS['rates'][m].extend(idx[m])
def path(part,s,m,i):
 return (home if i<7 else out)/part/f'{m}_{s}_{i}.npz'
def audit(p,m,i,s):
 j=json.loads(p.with_suffix('.json').read_text())
 assert (j['size'],j['task'],j['phase'],j['seed'],j['method'],j['idx'])==(SZ,TASK,'val',s,m,i)
 assert j['codes']==(src if i<7 else vt.book())
 assert j['rate']==vt.PARS['rates'][m][i] and j['sha']==vt.sha(p)
 if i<7:assert j['sha']==record['files'][p.name]
 return j
def close():
 files={};scores={};pick={};ids={}
 for m in chosen:
  values=[]
  for k,lr in enumerate(vt.PARS['rates'][m]):
   g=[]
   for s in vt.SEEDS:
    p=path('val',s,m,k);j=audit(p,m,k,s)
    assert j['roster']==ids.setdefault(s,j['roster'])
    with np.load(p,allow_pickle=False) as a:
     assert len(a['server'])==360 and list(a['ticks'])==[336,342,348,354,360]
     assert not {'ty','tpred','test'}.intersection(a.files)
     assert np.array_equal(a['valid'][:,0],(a['vpred']==a['vy']).mean(1))
     g.append(a['valid'].mean(0))
    files[p.name]=j['sha']
   values.append(np.mean(g,0).tolist())
  assert values[:7]==record['scores'][m]
  pick[m]=int(np.argmax(np.array(values)[:,0]));scores[m]=values
 save=dict(size=SZ,task=TASK,choice=pick,scores=scores,files=files,codes=vt.book(),scope='held',
           primary=vt.sha(original),rates=vt.PARS['rates'])
 q=vt.sealed()
 if q.exists():assert json.loads(q.read_text())==save
 else:vt.stamp(q,save)
 print('EXT_LOCK',SZ,TASK,pick,vt.sha(q),flush=True)
def execute(mode):
 held=mode=='held'
 if held:
  extra=json.loads(vt.sealed().read_text())
  assert extra['primary']==vt.sha(original) and extra['rates']==vt.PARS['rates']
 d=None
 for sd in vt.SEEDS:
  for method in sorted(idx):
   tests=[extra['choice'][method]] if held else [7,8,9]
   tests=[k for k in tests if k>=7]
   if not tests:continue
   lk=out/f'{mode}_{method}_{sd}.lock'
   with lk.open('a') as f:
    try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:continue
    runner=None
    for k in tests:
     dest=path(mode,sd,method,k)
     assert dest.is_relative_to(out) and dest==vt.pth(mode,sd,method,k)
     if vt.done(dest):continue
     if d is None:d=vt.Last(.14)
     if runner is None:runner=vt.Paired(mode,sd,d)
     assert runner.roster==audit(path('val',sd,method,0),method,0,sd)['roster']
     runner.run(method,k)
     assert vt.done(dest)
    del runner
p=argparse.ArgumentParser()
p.add_argument('mode',choices=['val','seal','held'])
a=p.parse_args()
if a.mode=='seal':close()
else:execute(a.mode)
print('END_EXTRA',SZ,TASK,a.mode,flush=True)
