"""Remote-only corpus, representation and training workflow for FedTwinCast."""
import os,sys,hashlib,io,csv,json,math,time,pathlib,platform,subprocess,collections
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false',CUBLAS_WORKSPACE_CONFIG=':4096:8')
ROOT=Path('/root/tmc190')
assert str(ROOT)=='/root/tmc190'
DATA=ROOT/'data'
MODEL=Path('/dev/shm/r190-tmc-3b/model')
NAME=sys.argv[1]
COUNT={'massive':60,'clinc':150,'banking':77}[NAME]
SIZES={'massive':[5490,5932,1972,2883],'clinc':[6000,9000,3000,4500],'banking':[4000,5003,1000,3080]}[NAME]
O=ROOT/'repl24'/'large'/NAME;FAST=MODEL.parent/NAME
O.mkdir(parents=True,exist_ok=True)
os.environ['TMC_TASK']=NAME
import numpy as np
import torch
from tokenizers import Tokenizer
torch.set_num_threads(2)
torch.manual_seed(1789)
torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
def digest(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def record(p,data):
 t=p.with_suffix('.partial')
 t.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
 t.replace(p)
@torch.inference_mode()
def cache():
 from transformers import Qwen2Model
 start=time.perf_counter()
 meta=json.loads((O.parent/'model.json').read_text())
 assert all(digest(MODEL/name)==line['sha'] for name,line in meta.items())
 net=Qwen2Model.from_pretrained(MODEL,local_files_only=True,dtype=torch.float16,attn_implementation='sdpa').eval()
 assert len(net.layers)==36 and net.config.hidden_size==2048 and not net.has_sliding_layers
 net.layers=net.layers[:35];net.norm=torch.nn.Identity();net.config.num_hidden_layers=35
 net.cuda()
 with np.load(O/'intent.npz') as z:X=z['X'];M=z['meta']
 p=FAST/'intent_pre.npy'
 out=np.lib.format.open_memmap(FAST/'pre.tmp',mode='w+',dtype='f2',shape=(len(X),32,2048))
 bs=128
 check=[]
 for j in range(0,len(X),bs):
  x=torch.as_tensor(X[j:j+bs],dtype=torch.long,device='cuda')
  a=net(input_ids=x,use_cache=False).last_hidden_state
  assert a.isfinite().all()
  if j==0:
   for k in (0,25,67):
    stop=M[k,4]
    b=net(input_ids=x[k:k+1,:stop],use_cache=False).last_hidden_state[0]
    rel=float((a[k,:stop].float()-b.float()).norm()/b.float().norm())
    assert rel<.04,rel
    check.append(rel)
  out[j:j+len(x)]=a.cpu().numpy()
  if (j//bs)%32==0:print('CACHE',NAME,j,len(X),round(time.perf_counter()-start,1),flush=True)
 out.flush();del out
 (FAST/'pre.tmp').replace(p)
 record(O/'intent_pre.json',dict(task=NAME,source=digest(O/'intent.npz'),sha=digest(p),model=digest(O.parent/'model.json'),layers_cached=35,dtype='float16',causal_relerr=check,elapsed=time.perf_counter()-start,peak=torch.cuda.max_memory_allocated()))
 print('CACHE OK',NAME,check,flush=True)
def train(seeds):
 from last_block import Last
 from intent_train import start_model,adapt,load,pathsave
 from sensitivity import attention
 raw=json.loads((O/'intent_pre.json').read_text())
 assert raw['sha']==digest(FAST/'intent_pre.npy') and raw['source']==digest(O/'intent.npz')
 check=json.loads((O/'last_check.json').read_text())
 assert len(check['relative'])==2 and max(check['relative'])<5e-5
 d=Last(.16)
 for seed in seeds:
  assert 62001<=seed<=62006
  stamp=O/f'train_{seed}.json'
  files=[O/f'source_{seed}.npz',O/f'intent_a_{seed}.npz',O/f'sens_intent_{seed}.npz']
  if stamp.exists():
   assert {p.name:digest(p) for p in files}==json.loads(stamp.read_text())['sha'];continue
  t=time.perf_counter()
  if not files[0].exists():pathsave(files[0],**start_model(d,seed))
  if not files[1].exists():pathsave(files[1],**adapt(d,seed,load(files[0]),.004))
  z=load(files[1])
  if not files[2].exists():attention(d,z,seed)
  f=load(files[2])
  assert z['stats'].shape==(4,2) and z['B'].shape==(25,32,2048) and z['clients'].shape==(120,8) and z['train'].shape==(240,) and np.isfinite(z['B']).all() and np.isfinite(z['train']).all()
  assert np.array_equal(z['B'][0],load(files[0])['B'])
  weights=np.trace(f['rowgram'],axis1=1,axis2=2)
  assert len(weights)==8 and weights.min()>0
  detail=dict(task=NAME,seed=seed,sha={p.name:digest(p) for p in files},input=raw['sha'],weights=(8*weights/weights.sum()).tolist(),elapsed_s=time.perf_counter()-t,dev=z['stats'].tolist(),n=24,rounds=120,peak_cuda_bytes=torch.cuda.max_memory_allocated())
  record(stamp,detail)
  print('TRAIN OK',NAME,seed,detail['dev'][-1],round(detail['elapsed_s'],2),flush=True)
if __name__=='__main__':
 action=sys.argv[2]
 if action=='cache':cache()
 elif action=='check':
  from last_block import validate
  validate()
 elif action=='train':train([int(v) for v in sys.argv[3:]])
 else:raise RuntimeError(action)
