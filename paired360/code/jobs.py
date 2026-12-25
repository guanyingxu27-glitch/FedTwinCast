if not __debug__:raise SystemExit('Run with assertions enabled')
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib,json,sys,os,time,subprocess,fcntl
import numpy as np
root=Path('/root/tmc190');base=root/'paired360'
assert Path.cwd()==root
size=os.environ['CSIZE'];spec=json.loads((base/'code/protocol.json').read_text())
n=int(sys.argv[1])
assert size in spec['models'] and 1<=n<=16
tasks=spec['tasks']
model=base/'results'/size
log=base/'logs';log.mkdir(exist_ok=True)

def digest(path):
 with path.open('rb') as fp:
  return hashlib.file_digest(fp,'sha256').hexdigest()

binding=json.loads((base/'binding.json').read_bytes())
mode=binding['mode']
assert mode in ('archived','fresh') and (base/'mode.txt').read_text().strip()==mode
plan=digest(base/'code/protocol.json')
pins=json.loads((base/'reference/manifest.json').read_bytes())
assert plan==pins['protocol'] and digest(root/'conv360/analysis/masks360.npz')==spec['masks']
runtime=binding['runtime']
for name in ('conv360/scripts/transfer.py','conv360/scripts/original.py','src/feedback.py'):
 assert digest(root/name)==runtime[name],name
if mode=='archived':
 for name,value in pins['historical'].items():
  assert binding[name]==value,name
else:
 assert binding['transfer']==runtime['conv360/scripts/transfer.py']
actions=base/'sealed'/(size+'_actions.npz')
assert digest(actions)==binding['actions'][size]
sources={}
with np.load(actions,allow_pickle=False) as data:
 for task in tasks:
  key=size+'_'+task
  lock=binding['locks'][key]
  if mode=='fresh':
   assert digest(root/'conv360/locks'/(key+'.json'))==lock['sha256']
  for seed in spec['seeds']:
   for panel in range(spec['links']):
    prefix=f'{task}_{seed}_{panel:02d}_'
    h=data[prefix+'hash']
    assert h.shape==(12,32) and h.dtype==np.uint8
    assert h[1].tobytes().hex()==binding['transfer'] and h[2].tobytes().hex()==lock['sha256']
    assert int(data[prefix+'idx'])==lock['index']
    sources[task,seed,panel]=h[0].tobytes().hex()
common=dict(size=size,mode='archive_checked',selection_mode=mode,plan=plan,
            code=digest(base/'code/paired.py'),sealed=binding['actions'][size],
            framework=runtime['conv360/scripts/original.py'],local=digest(root/'src/local_projection.py'),
            runtime_transfer=runtime['conv360/scripts/transfer.py'],source_code=binding['transfer'])

def has(t,s,i):
 f=model/t/f's{s}_p{i:02d}.json'
 npz=f.with_suffix('.npz')
 if not f.exists() and not npz.exists():return False
 if not f.is_file() or not npz.is_file():
  raise ValueError(f'Incomplete result pair at {f}. Preserve the partial files before retrying.')
 m=json.loads(f.read_bytes())
 expected=dict(common,task=t,seed=s,panel=i,source=sources[t,s,i],bytes=npz.stat().st_size,sha=digest(npz))
 mismatches=[k for k,v in expected.items()if m.get(k)!=v]
 if mismatches:raise ValueError(f'Receipt mismatch at {f}: {mismatches}')
 return True
def job(j):
 t,sd,ids=j
 label=t+'_'+str(sd)+'_'+'_'.join(map(str,ids))
 fd=(log/(label+'.lock')).open('a')
 fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
 missing=[str(i) for i in ids if not has(t,sd,i)]
 if missing:
  file=log/(label+'_'+str(time.time_ns())+'.out')
  print('START',time.strftime('%T'),file.name,flush=True)
  with file.open('x') as w:
   ret=subprocess.run([sys.executable,'-B',str(base/'code/paired.py'),str(sd),*missing],stdout=w,stderr=subprocess.STDOUT,env=dict(os.environ,TMC_TASK=t,FRACTION='.058'))
  if ret.returncode:raise ValueError((file.name,ret.returncode))
 assert all(has(t,sd,i)for i in ids)
 print('OK',time.strftime('%T'),label,flush=True)
 fd.close()

jobs=[]
for start in [0,5,10]:
 for task in tasks:
  for seed in spec['seeds']:
   ids=list(range(start,start+5))
   if not all(has(task,seed,i)for i in ids):jobs.append((task,seed,ids))
hold=(base/'queue.lock').open('a')
fcntl.flock(hold,fcntl.LOCK_EX|fcntl.LOCK_NB)
print('BEGIN',size,len(jobs),'parallel',n,time.strftime('%T'),flush=True)
with ThreadPoolExecutor(n)as pool:
 f=[pool.submit(job,j)for j in jobs]
 try:
  for x in as_completed(f):x.result()
 except:
  for y in f:y.cancel()
  raise
assert all(has(t,s,i) for t in tasks for s in spec['seeds'] for i in range(spec['links']))
print('DONE',size,len(list(model.glob('*/s*.json'))),time.strftime('%T'),flush=True)
