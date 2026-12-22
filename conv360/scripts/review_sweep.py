"""Start a clean validation sweep without any of the authors' cached training runs.
Run through tools/review.sh. Distinct directories for validation, lock and evaluation.
"""
from pathlib import Path
import os,sys,json,gc,fcntl,argparse,itertools
from contextlib import contextmanager
import numpy as np
import review_wide as w
import viewtrain as parent
assert __debug__ and os.environ['TMC_TASK']==w.TASK and os.environ['CSIZE']==w.SZ
models=w.orders;heads=w.study['heads'];seeds=w.SEEDS
vname='clean_gridv'
fingerprints={k:w.sha(w.S/k)for k in ['review_wide_plan.json','review_wide.py','review_plan.json']}
def rate(method,j):
 return w.study['fixed'][method]*w.eq['multipliers'][j]
def path(method,k,seed,head,prefix=vname):
 dest=w.addr(prefix,seed,head,method,rate(method,k))
 if prefix==vname and head=='multi' and method in models[:8] and not dest.exists():
  inherited=parent.pth('val',seed,method,k)
  if inherited.is_file():
   assert parent.done(inherited) and parent.PARS['rates'][method][k]==rate(method,k)
   with np.load(inherited,allow_pickle=False) as d:
    assert int(d['seed'])==seed and str(d['method'])==method and int(d['idx'])==k
    assert len(d['server'])==360 and d['ticks'].tolist()==w.eq['ticks']
    assert np.isclose(float(d['lr0']),rate(method,k),rtol=0,atol=1e-12)
   return inherited
 return dest
def inherited(p):
 return p.parent==parent.pth('val',62001,models[0],0).parent
@contextmanager
def locked(p):
 p.parent.mkdir(exist_ok=True,parents=True)
 with p.with_suffix('.lock').open('a') as guard:
  fcntl.flock(guard,fcntl.LOCK_EX)
  yield
def immutable(dst,payload):
 data=(json.dumps(payload,sort_keys=True,ensure_ascii=True,indent=2)+'\n').encode('utf8')
 with locked(dst):
  if not dst.exists():
   q=dst.with_suffix('.stage')
   with q.open('xb') as f:f.write(data)
   q.replace(dst)
  assert data==dst.read_bytes(),str(dst)
def lockfile(k):
 return w.DIR/'clean_choices'/w.SZ/w.TASK/f'steps{k}.json'
def validate(p,held=False):
 if inherited(p):assert (not held) and parent.done(p)
 else:assert w.ready(p),str(p)
 d=json.loads(p.with_suffix('.json').read_text())
 if not inherited(p):assert d['codes']['review_wide.py']==w.self_id
 with np.load(p,allow_pickle=False)as a:
  assert ('tpred'in a)==held
  assert a['ticks'][-5:].tolist()==w.eq['ticks']
  v=a['vpred'][-5:];y=a['vy']
  assert v.shape==(5,len(y)) and np.isfinite(v).all()
  return int((v==y).sum()),len(y),d['sha']
def select(steps):
 out=dict(k=steps,source=fingerprints,size=w.SZ,task=w.TASK,seed=seeds,locks={},files={})
 # All decisions depend exclusively on validation hits, with fixed tie order.
 for head in heads:
  h={}
  for method in models:
   totals=[];sizes=[]
   for j in range(steps):
    scores=[]
    for sd in seeds:
     cnt,n,fp=validate(path(method,j,sd,head))
     scores.append(cnt);sizes.append(n)
     out['files'][f'{head}/{method}/{j}/{sd}']=fp
    assert len(set(sizes))==1
    totals.append(sum(scores))
   k=int(np.argmax(totals))
   h[method]=dict(hits=totals,choice=k,lr=rate(method,k),n=sizes[0]*5*len(seeds))
  assert len({u['n']for u in h.values()})==1
  out['locks'][head]=dict(methods=h,peer=max(models[:6],key=lambda m:max(h[m]['hits'])))
 immutable(lockfile(steps),out)
 return out
def verify_pair(p,t):
 _,_,_=validate(p)
 validate(t,True)
 with np.load(p,allow_pickle=False)as u,np.load(t,allow_pickle=False)as v:
  for k in ['vy','server','roster','cost','rates','readout']:
   assert np.array_equal(u[k],v[k]),(k,p,t)
  for k in ['valid','vpred']:
   assert np.array_equal(u[k],v[k][-5:]),(k,p,t)
def run(a):
 held=a.phase in ('held','report')
 if a.phase=='dev': cfg=None
 else:
  cfg=select(a.steps)
  if a.phase=='seal':
   print('FROZEN',w.SZ,w.TASK,lockfile(a.steps),w.sha(lockfile(a.steps)))
   return
  w.permit=lockfile(a.steps)
 output=[];d=None
 for sd,head in itertools.product(a.seeds,a.heads):
  z=None
  for method in a.methods:
   jobs=[cfg['locks'][head]['methods'][method]['choice']] if held else list(range(a.steps))
   for k in jobs:
    section=f'clean_gridh{a.steps}' if held else vname
    dst=path(method,k,sd,head,section)
    if a.phase!='report' and not inherited(dst):
     with locked(dst):
      if not w.ready(dst):
       if d is None:d=w.Last(float(os.getenv('FRACTION','.5')))
       if z is None:z=w.Check(d,sd,head,held)
       z.run(section,method,rate(method,k),dst)
    if held:
     assert json.loads(dst.with_suffix('.json').read_text())['permit']==w.sha(w.permit)
     verify_pair(path(method,k,sd,head),dst)
     with np.load(dst,allow_pickle=False)as b:
      assert np.isclose((b['tpred'][-1]==b['ty']).mean(),b['test'][-1,0],rtol=0,atol=1e-12)
      output.append(dict(seed=sd,head=head,method=method,index=k,lr=rate(method,k),sha=w.sha(dst),acc=100*b['test'][-1,0],
        f1=100*b['test'][-1,1],ce=b['test'][-1,2],bytes=int(b['cost'][-1,-1])))
    else:validate(dst)
  del z;gc.collect()
 if a.phase=='report':
  assert len(output)==len(seeds)*len(models)*len(heads)
  immutable(w.permit.with_name(f'held{a.steps}.json'),dict(files=output,permit=w.sha(w.permit)))
  for head in heads:
   for m in models:
    v=[r['acc'] for r in output if r['head']==head and r['method']==m]
    print('mean',w.SZ,w.TASK,head,m,f'{np.mean(v):.6f}',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('phase',choices=['dev','seal','held','report'])
 p.add_argument('--steps',choices=(3,7),type=int,default=7)
 p.add_argument('--seeds',nargs='+',choices=seeds,type=int,default=seeds)
 p.add_argument('--methods',nargs='+',choices=models,default=models)
 p.add_argument('--heads',nargs='+',choices=heads,default=heads)
 opts=p.parse_args()
 if opts.phase=='report':assert opts.seeds==seeds and opts.methods==models and opts.heads==heads
 run(opts)
