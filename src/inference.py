"""Held-out predictions for frozen decisions. No labels or test metrics flow back to selection."""
from cellular import *
import torch
from last_block import Last,gpu
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
def confusion(y,p,k):
 cm=np.bincount(y*k+p,minlength=k*k).reshape(k,k)
 den=cm.sum(0)+cm.sum(1)
 present=cm.sum(1)>0
 f1=np.mean(2*np.diag(cm)[present]/den[present])
 return np.array([np.trace(cm)/cm.sum(),f1])
def gather(d,idx,A):
 sets=[];large=[]
 for j in range(0,len(idx),384):
  a=d.context(idx[j:j+384]);z=a.pop('x')@A;sets.append(a);large.append(z)
 return {k:torch.cat([u[k] for u in sets]) for k in a},torch.cat(large)
class Dataset:
 @torch.no_grad()
 def __init__(self,d,bank,role=3):
  self.d=d;self.bank=bank
  idx=np.flatnonzero(d.meta[:,1]==role)
  assert len(idx)==json.loads((O/'intent.json').read_text())['roles'][role]
  self.idx=idx
  self.k=int(d.meta[:,3].max())+1
  self.head={k[5:]:gpu(t) for k,t in bank.z.items() if k.startswith('head_')}
  self.y=d.meta[idx,3].astype('i4')
  n=len(idx);m=(n+23)//24
  perm=np.random.default_rng(1789).permutation(n)
  sub=np.resize(perm,24*m).reshape(m,24).T
  valid=np.arange(24*m).reshape(m,24).T<n
  true_index=sub[valid]
  self.inv=np.argsort(true_index)
  self.who=np.broadcast_to(np.arange(24)[:,None],valid.shape)[valid][self.inv]
  self.count=np.bincount(self.who,minlength=24)
  self.gindex=gpu(np.flatnonzero(valid.reshape(-1))[self.inv],torch.long)
  full=idx[sub.reshape(-1)]
  a,z=gather(d,full,gpu(bank.z['A']))
  assert np.array_equal(a['y'][self.gindex].cpu().numpy(),self.y)
  self.ctx=a;self.z=z
  z=z.reshape(24,m,32,32).double()
  take=gpu(valid)[:,:,None]&(torch.arange(32,device='cuda')[None,None,:]<gpu(d.meta[full,4].reshape(24,m))[:,:,None])
  z=(z*take[...,None]).reshape(24,-1,32)
  self.gram=(z.transpose(1,2)@z/take.sum((1,2))[:,None,None]).cpu().numpy()
  self.dense={}
 @torch.no_grad()
 def predict(self,B):
  logits=self.d.logits(self.ctx,self.z,gpu(B,torch.float32),self.head)
  assert torch.isfinite(logits).all()
  return logits.argmax(1)[self.gindex].cpu().numpy().astype('i2')
 def full(self,t):
  if t not in self.dense:
   B=self.bank.z['B'][t]
   self.dense[t]=self.predict(np.repeat(B[None],24,axis=0))
  return self.dense[t]
 def score(self,X,t):
  bank=self.bank
  B=bank.decode(X)
  residual=B.astype('f8')-bank.z['B'][t].astype('f8')
  linear=self.gram@residual
  w=np.repeat(bank.weight,256)
  assert np.array_equal(bank.order,np.arange(2048))
  project=np.einsum('nrd,nrd,d->n',linear,residual,w)
  assert project.min()>-1e-8
  loss=wb(X-bank.C[t],bank.weight)
  yhat=self.predict(B)
  correct=np.bincount(self.who,weights=(self.y==yhat),minlength=24).astype(int)
  return yhat,np.stack([loss,project,correct,self.count],1)
def raw_alt(blob,t):
 pair=[dual.unpack(f,t,j) for j,f in enumerate(decodewire(blob),1)]
 return (Packet.parse([el[1] for el in pair],t),Packet.parse([el[2] for el in pair],t))
def evaluate_one(sample,seed,profile,is_cell,plans=None,other=None):
 group='cell' if is_cell else 'main'
 bank=sample.bank
 all_methods=RULES+(['local_projection']+list(LINKS) if is_cell else [])+['complete']
 p=O/group/f'{seed}_{profile:02d}.npz'
 if not p.with_suffix('.json').exists():return None
 src=json.loads(p.with_suffix('.json').read_text())
 assert src['sha']==pdigest(p)
 raw=b.load(p)
 if is_cell:
  radio=np.load(ROOT/'cell/radio.npz')['mask'][profile]
  dest=radio[0]
  extra=other.stream(radio[1],radio[2])
  cp=O/'controls'/f'{seed}.npz'
  assert json.loads(cp.with_suffix('.json').read_text())['wire']==other.transcript.hexdigest()
  exloss=np.load(cp)['loss'][profile]
 else:
  dest=links()[1][profile]
 st=b.initial(24,bank)
 preds=[];details=[];summary=[]
 for t in range(1,25):
  if is_cell:
   frames=decodewire(raw['wire'][t-1])
   step,extra_models,db=next(extra)
   assert step==t
  else:frames=plans[t-1]
  packet=Packet.parse(frames,t)
  before=st;actual=dest[:,t-1]
  st=packet.forward(before,actual)
  if t not in REPORT_V:continue
  Y=[st[0]]*len(RULES)
  if t>13:
   Y=[]
   blob=raw['wire2' if is_cell else 'wire'][REPORT_V.index(t)-1]
   for j in range(5):
    if not is_cell:assert hasher(blob[j])==raw['wirehash'][t-1,j]
    front,back=raw_alt(blob[j],t)
    otherst=front.forward(before,actual)
    assert all(np.array_equal(x,y) for x,y in zip(st,otherst))
    Y.append(back.forward(before,actual)[0])
   assert np.array_equal(st[0],Y[0])
  if is_cell:
   groups,code=local_bytes(frames,bank.C[t],t)
   loc,_,_=paired_work(st[0],groups,code,actual,bank,bank.C[t])
   Y=Y+[loc]+list(extra_models)
  cache={};out=[];delta=[]
  for X in Y:
   key=hasher(X)
   if key not in cache:cache[key]=sample.score(X,t)
   label,data=cache[key];out.append(label);delta.append(data)
  if is_cell:
   np.testing.assert_allclose(np.array(delta)[:, :,0],np.concatenate((raw['loss'][t-1],exloss[t-1])),atol=1e-8,rtol=1e-12)
  elif t>13:
   direct=raw['outcome'][t-14]
   np.testing.assert_allclose(np.array(delta)[:,:,0],direct[:,:,0]+direct[:,:,1],atol=1e-8,rtol=1e-12)
  out.append(sample.full(t))
  base=out[0]
  right=np.bincount(sample.who,weights=(sample.y==out[-1]),minlength=24).astype(int)
  delta.append(np.stack([np.zeros(24),np.zeros(24),right,sample.count],1))
  if t==8:assert all(np.array_equal(x,base) for x in out[:5])
  preds.append(out);details.append(delta)
  summary.append([np.r_[confusion(sample.y,yhat,sample.k),np.sum((base!=sample.y)&(yhat==sample.y)),np.sum((base==sample.y)&(yhat!=sample.y))] for yhat in out])
 return preds,details,summary,all_methods,src['sha']
@torch.no_grad()
def evaluate(d,seed,is_cell,selection=None):
 group='cell' if is_cell else 'main'
 names=range(18 if is_cell else 15)
 if selection is not None:names=selection
 root=O/('infer_'+group);root.mkdir(exist_ok=True)
 todo=[]
 for q in names:
  p=O/group/f'{seed}_{q:02d}.json'
  stamp=root/f'{seed}_{q:02d}.json'
  if stamp.exists():
   assert pdigest(stamp.with_suffix('.npz'))==json.loads(stamp.read_text())['sha'];continue
  if p.exists():todo.append(q)
 if not todo:return 0
 start=time.perf_counter()
 bank=taskbank(seed);sample=Dataset(d,bank)
 if is_cell:
  plans=None;other=Down(bank)
 else:
  plans=[b.encode(x,t) for t,x in enumerate(load_plans(O/f'plans_{seed}.npz'),1)];other=None
 for q in todo:
  path=root/f'{seed}_{q:02d}.npz'
  preds,details,summary,methods,digest=evaluate_one(sample,seed,q,is_cell,plans,other)
  writer(path,preds=preds,identity=sample.idx,receiver=sample.who,y=sample.y,detail=details,fields='weighted_loss held_projection correct count',summary=summary,summary_fields='accuracy macro_f1 fixes new_errors',methods=methods,version=REPORT_V)
  dump(path.with_suffix('.json'),dict(task=TASK,seed=seed,panel=q,sha=pdigest(path),panel_file=digest,time=time.perf_counter()-start))
 print('PREDICTED',TASK,seed,group,len(todo),round(time.perf_counter()-start,2),flush=True)
 return len(todo)
if __name__=='__main__':
 d=Last(.74)
 if sys.argv[1]=='test':
  for g,p in [(False,0),(True,1)]:evaluate(d,62001,g,[p])
 else:
  for g in [False,True]:
   if sys.argv[1] not in ['all','cell' if g else 'main']:continue
   for n in NS:evaluate(d,n,g)
 print('FINISHED PASS',TASK,torch.cuda.max_memory_allocated())
