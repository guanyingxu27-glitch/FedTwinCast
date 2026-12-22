"""Remote-only corpus, representation and training workflow for FedTwinCast."""
import os,sys,hashlib,io,csv,json,math,time,pathlib,platform,subprocess,collections
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false',CUBLAS_WORKSPACE_CONFIG=':4096:8')
ROOT=Path(__file__).resolve().parent.parent
assert str(ROOT)=='/root/tmc190'
DATA=ROOT/'data'
MODEL=ROOT/'model'
NAME=sys.argv[1]
COUNT={'massive':60,'clinc':150,'banking':77}[NAME]
SIZES={'massive':[5490,5932,1972,2883],'clinc':[6000,9000,3000,4500],'banking':[4000,5003,1000,3080]}[NAME]
O=ROOT/'tasks'/NAME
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
def select_split(labels,n,amount,rng):
 # Allocate by largest remainder, class index breaks ties deterministically.
 u=np.bincount(labels,minlength=n).astype('i8')
 take=u*amount//len(labels)
 order=np.argsort(-(u*amount%len(labels)),kind='stable')
 take[order[:amount-take.sum()]]+=1
 keep=np.zeros(len(labels),bool)
 for i,num in enumerate(take):
  keep[rng.permutation(np.flatnonzero(labels==i))[:num]]=True
 assert keep.sum()==amount
 return keep
def corpus():
 if NAME=='massive':
  import shutil
  src=DATA/'intent.npz'
  assert digest(src)=='9323229d08b5a7f9b36442f9bab9927f00a7181828e00363ca1372722fd15da8'
  shutil.copyfile(src,O/'intent.npz')
  return
 rng=np.random.default_rng(1789)
 if NAME=='clinc':
  raw=json.loads((DATA/'clinc_full.json').read_text())
  train,val,test=(raw[p] for p in ('train','val','test'))
  names=sorted(set(x[1] for x in train))
  assert len(names)==150 and len(train)==15000 and len(val)==3000 and len(test)==4500
  assert set(collections.Counter(x[1] for x in train).values())=={100}
 else:
  names=json.loads((DATA/'banking_categories.json').read_text())
  def read(split):
   with (DATA/f'banking_{split}.csv').open(encoding='utf-8-sig',newline='') as f:
    rd=csv.DictReader(f)
    return [(row['text'],row['category']) for row in rd]
  train=read('train');test=read('test')
  assert len(train)==10003 and len(test)==3080
  val=[]
 assert len(set(names))==COUNT
 label={v:i for i,v in enumerate(names)}
 allrows=train+val+test
 y=np.array([label[x[1]] for x in allrows],dtype='i4')
 role=np.full(len(y),3,'i4')
 role[:len(train)]=1
 if NAME=='banking':
  role[np.flatnonzero(select_split(y[:len(train)],COUNT,SIZES[2],rng))]=2
 else:role[len(train):len(train)+len(val)]=2
 other=np.flatnonzero(role==1)
 role[other[select_split(y[other],COUNT,SIZES[0],rng)]]=0
 if NAME=='clinc':
  assert np.all(np.bincount(y[role==0])==40) and np.all(np.bincount(y[role==1])==60)
 # Randomize within role, avoiding class-blocked calibration. Stable original id retained.
 idx=np.concatenate([rng.permutation(np.flatnonzero(role==r)) for r in range(4)])
 role,y=role[idx],y[idx]
 t=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
 end=t.encode('\nIntent:',add_special_tokens=False).ids
 X=np.zeros((len(idx),32),'i4');meta=[];truncated=0
 for j,k in enumerate(idx):
  a=t.encode(allrows[k][0].strip(),add_special_tokens=False).ids
  truncated+=int(len(a)+len(end)>32)
  tokens=a[:32-len(end)]+end
  X[j,:len(tokens)]=tokens
  meta.append([k,role[j],0,y[j],len(tokens)])
 rng=np.random.default_rng(1789)
 alloc=np.full(len(y),-1,dtype='i8')
 prior=rng.dirichlet(np.full(64,.35),size=COUNT)
 u=np.zeros(64,dtype=int)
 for k in rng.permutation(np.flatnonzero(role==1)):
  w=prior[y[k]]*(u<math.ceil(SIZES[1]/64))
  i=rng.choice(64,p=w/w.sum())
  alloc[k]=i;u[i]+=1
 assert u.min()>=8
 np.savez(O/'intent.npz',X=X,meta=np.asarray(meta,'i4'),client=alloc,intents=names,locales=['en'],truncated=truncated)
def init():
 assert torch.cuda.is_available()
 manifest=json.loads((DATA/'manifest.json').read_text())
 for k,v in manifest.items():assert digest(ROOT/k)==v,k
 corpus()
 with np.load(O/'intent.npz',allow_pickle=False) as z:
  m=z['meta'];u=z['client'];x=z['X']
  assert np.array_equal(np.flatnonzero(m[:,1]==0),np.arange(SIZES[0]))
  assert len(set(m[:,0]))==len(m) and m.shape==(sum(SIZES),5)
  assert x.shape==(len(m),32) and ((m[:,4]>0)&(m[:,4]<=32)).all()
  assert ((m[:,1]==1)==(u>=0)).all()
  n=np.bincount(u[u>=0]); assert len(n)==64 and min(n)>=8
  roles=np.bincount(m[:,1]).tolist()
  assert roles==SIZES
  cls=[len(set(m[m[:,1]==k,3])) for k in range(4)]
  assert len(z['intents'])==COUNT and cls[0]==COUNT
  fields=dict(task=NAME,roles=roles,classes=cls,sha=digest(O/'intent.npz'),min_client=int(min(n)),max_client=int(max(n)),allocation=digest_buf(m.tobytes()+u.tobytes()),clients=n.tolist())
  record(O/'intent.json',fields)
  print('DATA',NAME,roles,cls,min(n),max(n),fields['sha'])
def digest_buf(b):return hashlib.sha256(b).hexdigest()
@torch.inference_mode()
def cache():
 from transformers import Qwen2Model
 start=time.perf_counter()
 assert digest(MODEL/'model.safetensors')=='dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee'
 net=Qwen2Model.from_pretrained(MODEL,local_files_only=True,dtype=torch.float16,attn_implementation='sdpa').eval()
 assert len(net.layers)==28 and net.config.hidden_size==1536 and not net.has_sliding_layers
 net.layers=net.layers[:27];net.norm=torch.nn.Identity();net.config.num_hidden_layers=27
 net.cuda()
 with np.load(O/'intent.npz') as z:X=z['X'];M=z['meta']
 p=O/'intent_pre.npy'
 out=np.lib.format.open_memmap(O/'pre.tmp',mode='w+',dtype='f2',shape=(len(X),32,1536))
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
 (O/'pre.tmp').replace(p)
 record(O/'intent_pre.json',dict(task=NAME,source=digest(O/'intent.npz'),sha=digest(p),model=digest(MODEL/'model.safetensors'),layers_cached=27,dtype='float16',causal_relerr=check,elapsed=time.perf_counter()-start,peak=torch.cuda.max_memory_allocated()))
 print('CACHE OK',NAME,check,flush=True)
def train(seeds):
 from last_block import Last
 from intent_train import start_model,adapt,load,pathsave
 from sensitivity import attention
 raw=json.loads((O/'intent_pre.json').read_text())
 assert raw['sha']==digest(O/'intent_pre.npy') and raw['source']==digest(O/'intent.npz')
 check=json.loads((O/'last_check.json').read_text())
 assert len(check['relative'])==2 and max(check['relative'])<5e-5
 d=Last(.82)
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
 if action=='data':init()
 elif action=='cache':cache()
 elif action=='check':
  from last_block import validate
  validate()
 elif action=='train':train([int(v) for v in sys.argv[3:]])
 else:raise RuntimeError(action)
