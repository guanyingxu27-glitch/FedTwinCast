"""24-round causal feedback into local training. Matched-vs-diverging paths.
One work-only fork, one no-repair fork and one training-from-work fork.
Only the original gains ever write X and V, including in the last fork."""
from inference import *
import feedback as fb,torch.nn.functional as F
from intent_train import take
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.use_deterministic_algorithms(True)
Q=24
gpu32=lambda x:torch.as_tensor(np.ascontiguousarray(x),device='cuda',dtype=torch.float32)
def fixed_orders(d,seed):
 rng=np.random.default_rng(88491+seed)
 # 64 disjoint partitions shared by 24 receivers. Assign all rows once.
 owner=rng.permutation(64)%Q
 clients=[np.flatnonzero((d.meta[:,1]==1)&np.isin(d.clients,np.flatnonzero(owner==i))) for i in range(Q)]
 assert np.array_equal(np.sort(np.concatenate(clients)),np.flatnonzero(d.meta[:,1]==1))
 assert sorted(np.bincount(owner))==[2]*8+[3]*16
 active=np.stack([rng.permutation(Q).reshape(3,8) for _ in range(8)]).reshape(24,8)
 batches=np.array([[[rng.choice(clients[i],8,replace=False) for i in team] for _ in range(2)] for team in active])
 assert np.all(d.meta[batches,1]==1)
 return owner,active,batches
def hashfields(*data):
 return hashlib.sha256(b''.join(np.ascontiguousarray(x).tobytes() for x in data)).hexdigest()
def prep(d,seed):
 bank=taskbank(seed);z=bank.z
 head={k[5:]:gpu32(v) for k,v in z.items() if k.startswith('head_')}
 A=gpu32(z['A']);B=gpu32(z['B'][0]).clone()
 return bank,A,B,head,fixed_orders(d,seed)
def eval_head(d,context,z,head,B):
 with torch.no_grad():return d.logits(context,z,B,head)
def train_local(d,A,head,start,indices,context=None,eta=.04):
 x=start.detach()
 assert len(indices)==2 and indices.shape==(2,8,8)
 for h,ix in enumerate(indices):
  c=d.context(ix.ravel()) if context is None else context[h]
  x=x.detach().requires_grad_()
  scores=d.logits(c,c['x']@A,x,head)
  objective=F.cross_entropy(scores,c['y'],reduction='none').reshape(8,8).mean(1)
  grad,=torch.autograd.grad(objective.sum(),[x])
  scale=torch.linalg.vector_norm(grad,dim=(1,2),keepdim=True).clip(min=1.)
  x=x.detach()-eta*grad/scale
 return (start.detach()-x)/(2*eta)
def transform(bank,B):
 Z=(take(B).astype('f8')-bank.offset)[...,bank.order]
 return bank.L@Z.reshape(32,8,256).swapaxes(0,1)
class Server:
 def __init__(self,B,lr):
  self.B=B.clone().requires_grad_()
  self.opt=torch.optim.AdamW([self.B],lr=lr,weight_decay=.01,eps=1.e-7)
 def push(self,grad):
  self.opt.zero_grad(set_to_none=True)
  self.B.grad=grad.mean(0)
  torch.nn.utils.clip_grad_norm_([self.B],.5)
  self.opt.step()
  assert torch.isfinite(self.B).all()
  return self.B.detach()
def payload(feeds):
 raw,frames,reports,ws,digits,timer=fb.path_col(feeds.transpose(1,0,2))
 additional=[len(f)-12 for f in frames]
 q=1;v=0;paid=[];base=256**98
 for k in range(12):
  q,v,bs=fb.advance(q,v,ws[k],digits[k],base)
  paid.append(bs)
  assert len(bs)+additional[k]<=128
 tail=fb.byte_width(q)
 assert tail<=98
 rank=0
 for dig,radix in zip(digits[:12][::-1],ws[:12][::-1]):rank=rank*radix+dig
 assert fb.recover(ws[:12],paid,v,base)==rank
 sizes=np.array([additional[k]+len(paid[k]) for k in range(12)]+[30+tail]+[30]*11)
 return 24*41+40+sizes
def fit_deploy(plan,packets,raw,obs,C,w,pred):
 # Same sign screen, scoring, conservative fallback and wire code as the main
 # experiment. Omit report-only ray enumeration during online optimization.
 p,inv,ix=reverse(packets,obs,raw,C)
 z=Decision.__new__(Decision)
 labels,k,mat=qd.labels_of(p);pair=qd.propose(plan,p)
 z.labels=labels;z.k=k;z.inv=inv;z.ix=ix;z.p=p;z.pair=pair
 z.g=qd.contributions(plan,p,w,pair);z.setup=(raw,C,w,pred,None)
 z.codes=[];z.scores=[];z.hist=[];z.records=False;z.seen={};z.metrics=collections.Counter()
 z.stat=collections.Counter()
 z.orig,z.edit=code_values(raw,labels,pair)
 ref,xf,support,envelope=dense_coeff(raw,pred,C,w,ix,p.label,pair[0],pair[1],k,p)
 z.ref=ref;z.support=support;z.certs=envelope
 for j,r in enumerate(labels):z.group(j,r,False)
 z.codes=np.asarray(z.codes).T;z.scores=np.asarray(z.scores).T
 return z
class Causal:
 def __init__(self,bank,prior,masks):
  self.data=bank;self.state=b.initial(24,bank);self.work=self.state[0]
  self.hist=b.History(bank,b.CFG,prior);self.inputs=[];self.sent=[];self.obs=masks
  self.t=0;self.proofs=[];self.hashes=[];self.present=[];self.costs=[]
 def send(self,B):
  self.t+=1;t=self.t
  bank=self.data;w=bank.weight
  C=transform(bank,B);plan=self.hist.release(C,False);self.hist.observe(None)
  f=b.encode(plan,t);pkt=Packet.parse(f,t)
  before=self.state;old=new=pkt;wire=f;used=0;unknown=0
  if t>=14:
   z=fit_deploy(plan,self.sent,pkt,np.stack(self.inputs,1),C,w,before[0]+RHO*before[1])
   org,alt,wire,applied,_,_=serial(plan,t,f,z,4)
   old=Packet.parse(org,t);new=Packet.parse(alt,t)
   used=int(np.count_nonzero(applied));unknown=int(z.metrics['unresolved_selected_groups'])
   self.proofs.append(z.hist)
  self.hashes.append(hashlib.sha256(b''.join(wire)).hexdigest())
  # The emitter has committed to its frames before revealing the received packets.
  mask=self.obs[:,t-1]
  self.sent.append(pkt);self.inputs.append(mask)
  base=pkt.forward(before,mask)
  actual=old.forward(before,mask)
  self.work=new.forward(before,mask)[0]
  assert all(np.array_equal(x,y) for x,y in zip(base,actual))
  self.state=actual
  harm=wb(self.work-C,w)-wb(actual[0]-C,w)
  self.present.append([used,unknown,int((harm>0).sum()),float(harm.max()),float(harm.mean()),int((harm<0).sum())])
  self.costs.append(sum(len(u)+28 for u in wire));assert self.costs[-1]==8432
  return actual[0],self.work
def prepare_test(d,bank):
 return Dataset(d,bank,3)
def same(x,y):return bool(torch.equal(x,y))
def closed(d,info,seed,profile,flags,prior,test):
 dest=ROOT/'repl24'/'large'/'closed'/TASK;dest.mkdir(parents=True,exist_ok=True)
 data=dest/f'{seed}_{profile:02d}.npz';stamp=data.with_suffix('.json')
 if stamp.exists():assert json.loads(stamp.read_text())['sha']==pdigest(data);return
 clock=time.perf_counter()
 bank,A,B,head,(owner,active,batches)=info
 masks=flags[profile];proof=b.load(ROOT/f'comm/g{profile:02d}-n24.npz')
 assert np.array_equal(ALL[proof['history'].T],masks[:,:13])
 normal=Server(B,.004);isolated=Server(B,.004);trained=Server(B,.004)
 first=Causal(bank,prior,masks);third=Causal(bank,prior,masks)
 independent=b.initial(24,bank)
 stats=[];seals=[];testrows=[];predictions=[];code=[]
 for step,who in enumerate(active):
  t=step+1
  # A separate, no-correction receiver array is used for the equality test.
  start0=gpu32(bank.decode(independent[0][who]))
  start1=gpu32(bank.decode(first.state[0][who]))
  start2=gpu32(bank.decode(third.work[who]))
  assert same(start0,start1)
  contexts=tuple(d.context(ix.ravel()) for ix in batches[step])
  gradients=[train_local(d,A,head,v,batches[step],contexts) for v in (start0,start1,start2)]
  assert same(gradients[0],gradients[1])
  B0,B1,B2=[server.push(u) for server,u in zip((normal,isolated,trained),gradients)]
  assert same(B0,B1)
  if t<=14:assert same(B1,B2)
  ref,work=first.send(B1)
  independent=first.sent[-1].forward(independent,masks[:,step])
  # Equal target and full model history up to the fork. Duplicate in memory
  # before the first potentially different training origin.
  if t<=14:
   import copy
   if t==14:third=copy.deepcopy(first)
   else:third.state=independent;third.work=independent[0]
   v=work
  else:
   _,v=third.send(B2)
  assert all(np.array_equal(x,y) for x,y in zip(independent,first.state))
  n0=float((start2-start1).norm());n1=float((gradients[2]-gradients[1]).norm());n2=float((B2-B1).norm())
  stats.append([n0,n1,n2,1,1,1,1])
  seals.append([hasher(take(x)) for x in (start0,start1,gradients[0],gradients[1],B0,B1,B2)])
  if t in REPORT_V:
   row=[];pred=[]
   for k,x in enumerate((ref,work,v)):
    yhat=test.predict(bank.decode(x))
    row.append(confusion(test.y,yhat,test.k));pred.append(yhat)
   predictions.append(pred);testrows.append(row)
 writer(data,measured=stats,fields='input_diff upload_diff server_diff same_cache same_start same_upload same_target',proof=seals,wire1=first.hashes,wire3=third.hashes,
   effect1=first.present,effect3=third.present,utility=testrows,pred=predictions,labels=test.y,clients=test.who,owner=owner,active=active,batches=batches,
   up=8*32*2048*4,down=first.costs,feedback=payload(masks))
 dump(stamp,dict(seed=seed,panel=profile,sha=pdigest(data),task=TASK,seconds=time.perf_counter()-clock,
  training_hash=hashfields(owner,active,batches),cf=hasher(masks)))
 print('CLOSED',seed,profile,round(time.perf_counter()-clock,2),round(stats[-1][2],8),flush=True)
if __name__=='__main__':
 assert TASK in ('massive','clinc','banking')
 train,radio,_=links()
 prior=pre_prior(train)
 d=Last(.12)
 seed=int(sys.argv[1]);inputs=prep(d,seed)
 test=prepare_test(d,inputs[0])
 for p in map(int,sys.argv[2:]):closed(d,inputs,seed,p,radio,prior,test)
