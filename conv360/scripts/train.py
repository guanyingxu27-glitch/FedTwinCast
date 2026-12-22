"""Long FL trajectories for the two Qwen adapters. All real training runs on the TMC cloud GPU.
Validation grid, independently locked confirmation tests and constant-rate controls.
No data or code from another instance. Run through the working tree created by tools/stage.py.
"""
from pathlib import Path
import json,sys,os,datetime,hashlib,math,time,functools,traceback
R=Path('/root/tmc190');C=R/'conv360';S=C/'scripts';P=R/'repl24'
assert Path.cwd()==R and __debug__
SZ=os.environ['CSIZE'];TASK=os.environ['TMC_TASK']
protocol=json.loads((S/'protocol.json').read_text())

BASE=P if SZ=='q15' else P/'large'
PP=(R/'src' if SZ=='q15' else P/'large_code')
assert SZ in protocol['models'] and TASK in protocol['tasks']
SEEDS=protocol['seeds'];METHODS=protocol['methods'];MUL=protocol['multipliers'];TOTAL=protocol['nominal']
def sha(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def stamp(path,out):
 path.parent.mkdir(parents=True,exist_ok=True)
 q=path.with_suffix(path.suffix+'.next')
 q.write_text(json.dumps(out,ensure_ascii=False,allow_nan=False,sort_keys=True)+'\n');q.replace(path)
def model_lock():
 return C/'locks'/(SZ+'_'+TASK+'.json')
def result(stage,seed,m,idx):
 return C/'runs'/SZ/TASK/stage/f'{m}_{seed}_{idx}.npz'
def bins(t):
 return t in (0,1) or (t<=24 and t%3==0) or t%6==0
def sched(t,mode):
 if mode=='flat' or t<=24:return 1.
 return .02+.98*(1.+math.cos(math.pi*min(1.,(t-24)/216.)))*.5
# Before importing torch, single-threaded host libraries limit contention.
import numpy as np
def loadz(path):
 with np.load(path,allow_pickle=False) as f:return {k:f[k] for k in f.files}
from federated import Held, torch, logits, confusion, F, take, prep, ROOT_REL, b, ALGS, SZ_A, SZ_B, SZ_AB, SZ_R, REF_RATES, hashfields, gpu32, Server, Causal, payload, train_local, adam_local, procrustes, flex_retract, individual_otab, sizebase, comm, hasher, Last
import federated as alg
import reliable as rel
import closed as loop
import last_block
import threadpoolctl
threadpoolctl.threadpool_limits(limits=1,user_api='blas')
torch.set_num_threads(1)
assert torch.cuda.is_available() and torch.are_deterministic_algorithms_enabled()
assert R==Path('/root/tmc190') and TASK==os.environ['TMC_TASK']
assert SZ==os.environ['CSIZE'] and set(METHODS)==set(ALGS)
assert str(ROOT_REL)==str(BASE/'retrain'/TASK)
assert str(b.__file__)==str(P/'serializer2'/'baseline.py')
assert last_block.__file__==str(PP/'last_block.py')
def prep_long(d,seed,n):
 bank,A,B,head,(owner,active,batches)=prep(d,seed)
 # Generate a sequence of 24-round blocks, continuing the same random state.
 # Matching old simultaneous participants requires sampling the 24 rounds in blocks.
 rng=np.random.default_rng(88491+seed)
 assert np.array_equal(owner,rng.permutation(64)%24)
 clients=[np.flatnonzero((d.meta[:,1]==1)&np.isin(d.clients,np.flatnonzero(owner==i))) for i in range(24)]
 teams=[];samples=[]
 for _ in range((n+23)//24):
  aa=np.stack([rng.permutation(24).reshape(3,8) for i in range(8)]).reshape(24,8)
  ss=np.array([[[rng.choice(clients[i],8,replace=False) for i in team] for j in range(2)] for team in aa])
  teams.append(aa);samples.append(ss)
 assert np.array_equal(teams[0],active) and np.array_equal(samples[0],batches)
 aa=np.concatenate(teams)[:n];ss=np.concatenate(samples)[:n]
 assert np.all(d.meta[ss,1]==1) and aa.shape==(n,8)
 assert np.all(np.sort(aa.reshape(-1,24),axis=1)==np.arange(24))
 return bank,A,B,head,(owner,aa,ss)
