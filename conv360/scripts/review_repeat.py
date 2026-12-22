"""New training seeds. No rate search, no learning curve or test-informed winner selection."""
import argparse,json,gc,fcntl,os,itertools
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import review_wide as w
import fresh as f
assert __debug__ and w.SEEDS==list(range(62001,62007))
P=w.S/'review_repeat_plan.json'
design=json.loads(P.read_text())
assert design['methods']==w.orders and design['heads']==w.study['heads']
assert design['rounds']==360 and w.SZ in design['models'] and w.TASK in design['tasks']
seeds=tuple(design['seeds'])
assert seeds==tuple(range(62301,62307)) and not set(seeds)&set(f.SEEDSET)
for a,b in design['excluded']:assert not set(seeds)&set(range(a,b+1))
inputs={name:w.sha(w.S/name)for name in design['original_files']}
if (w.S/'review_paths.json').is_file():
 # Portable build: remapped script checksums, generated during verified installation.
 assert inputs==json.loads((w.S/'review_paths.json').read_text())
else:assert inputs==design['original_files']
f.SEEDSET=seeds
f.aerial.NS=seeds
f.protocol=w.sha(P)
f.root=w.DIR/'review_repeat_seeds'/w.SZ/w.TASK
mode='repeat'
def path(sd):
 return w.addr(mode,sd,'init','warm',1.)
def provenance(sd):
 return dict(plan=w.sha(w.plan),study=w.sha(P),driver=w.sha(Path(__file__)),secondary=w.sha(w.eplan),
    inputs=inputs,initialization=w.sha(f.start(sd)),settings=w.sha(w.choices),seed=sd,task=w.TASK,size=w.SZ)
@contextmanager
def lock(t):
 t.parent.mkdir(exist_ok=True,parents=True)
 with t.with_suffix('.lock').open('a') as guard:
  try:fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:
   yield False
   return
  yield True
def verified(sd):
 t=path(sd)
 f.ready(sd)
 assert json.loads(t.with_suffix('.json').read_text())==dict(sha=w.sha(t),**provenance(sd))
def setup(sd):
 t=path(sd)
 with lock(t)as mine:
  if not mine:return
  if t.with_suffix('.json').is_file():
   verified(sd);return
  if not f.start(sd).is_file():f.prepare(sd)
  f.ready(sd)
  p=t.with_suffix('.stage')
  with p.open('wb')as stream:
   np.savez_compressed(stream,receipt=np.frombuffer(f.start(sd).read_bytes(),dtype=np.uint8),
       inputs=np.frombuffer(f.mv.cmeta(sd,False).read_bytes(),dtype=np.uint8),held=np.frombuffer(f.mv.cmeta(sd,True).read_bytes(),dtype=np.uint8))
  p.replace(t)
  w.stamp(t.with_suffix('.json'),dict(sha=w.sha(t),**provenance(sd)))
  verified(sd)
  print('REPEAT_INPUT_OK',w.SZ,w.TASK,sd,flush=True)
def rates():
 p=w.S/f'wide_lock_{w.SZ}_{w.TASK}.json'
 data=json.loads(p.read_text())
 assert data['protocol']==w.sha(w.eplan) and data['source']==w.self_id and data['pair']==[w.SZ,w.TASK]
 for head in design['heads']:
  row=data['rates'][head];assert set(row)==set(w.orders)
  for name,record in row.items():
   k=int(np.argmax(record['hits']))
   assert len(record['hits'])==7 and record['choice']==k
   assert record['lr']==w.study['fixed'][name]*w.eq['multipliers'][k]
  assert data['leader'][head]==max(w.orders[:6],key=lambda m:max(row[m]['hits']))
 return p,data['rates']
def repeat(chosen,heads,methods):
 w.permit,r=rates()
 d=None
 for sd in chosen:
  verified(sd)
  for head in heads:
   order=np.random.default_rng(sd+design['tasks'].index(w.TASK)*18+design['models'].index(w.SZ)*184).permutation(w.orders)
   trial=None
   for m0 in order:
    m=str(m0)
    if m not in methods:continue
    step=r[head][m]['lr'];dst=w.addr(mode,sd,head,m,step)
    with lock(dst) as mine:
     if not mine:continue
     if not w.ready(dst):
      if d is None:d=w.Last(float(os.getenv('FRACTION','.14')))
      if trial is None:trial=w.Check(d,sd,head,True)
      trial.run(mode,m,step,dst)
     assert w.ready(dst)
     meta=json.loads(dst.with_suffix('.json').read_text())
     assert meta['permit']==w.sha(w.permit) and meta['mode']==mode and meta['seed']==sd
     assert meta['method']==m and meta['head']==head and meta['rate']==step
     assert meta['codes']['review_wide.py']==w.self_id
   del trial;gc.collect();w.torch.cuda.empty_cache()
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('phase',choices=['init','held','check'])
 p.add_argument('--seeds',nargs='+',type=int,choices=seeds,default=seeds)
 p.add_argument('--heads',nargs='+',choices=design['heads'],default=design['heads'])
 p.add_argument('--methods',nargs='+',choices=design['methods'],default=design['methods'])
 args=p.parse_args()
 if args.phase=='init':
  for sd in args.seeds:setup(sd)
 elif args.phase=='held':repeat(args.seeds,args.heads,args.methods)
 else:
  rates()
  for sd in args.seeds:verified(sd)
 print('END_REPEAT',w.SZ,w.TASK,args.phase,len(args.seeds),flush=True)
