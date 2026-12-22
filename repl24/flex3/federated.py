"""Controlled FedEx-LoRA, FedOTAB, Fed-SB, FFA-LoRA, factor averaging, FlexLoRA and FedRot-LoRA under a common last-layer Q fine-tuning task.
The final role is evaluated only after the per-dataset validation sweep is locked.
"""
from reliable import *
import scipy.linalg
from dataclasses import dataclass
def merge(ctx,a,b=None):
 if a is None:return ctx
 x=ctx['x'];pos=ctx['pos'];row=torch.arange(len(pos),device='cuda')
 z=x@a
 if b is not None:z=z@b
 return dict(ctx,q=ctx['q']+z[row,pos],kv=ctx['kv'])
def grouped(x,a):
 if a.ndim==2:return x@a
 return torch.bmm(x.reshape(len(a),-1,2048),a).reshape(len(x),32,32)
def logits(d,c,a,b,head,base=None):
 if base is not None:c=merge(c,*base)
 return d.logits(c,grouped(c['x'],a),b,head)
def adam_local(d,head,indices,A,B,lr,flags=(1,1),base=None,R=None):
 assert A.shape==(8,2048,32) and B.shape==(8,32,2048)
 if R is not None:
  mid=R.repeat(8,1,1).detach().requires_grad_()
  parameters=[mid]
 else:
  A=A.detach().clone().requires_grad_(bool(flags[0]));B=B.detach().clone().requires_grad_(bool(flags[1]))
  parameters=[p for p in [A,B] if p.requires_grad]
 opt=torch.optim.AdamW(parameters,lr=lr,weight_decay=.01)
 for idx in indices:
  c=d.context(idx.ravel())
  q=logits(d,c,A,mid@B if R is not None else B,head,base)
  loss=F.cross_entropy(q,c['y'],reduction='none').reshape(8,8).mean(1)
  opt.zero_grad(set_to_none=True);loss.sum().backward()
  with torch.no_grad():
   den=sum(x.grad.square().sum((1,2)) for x in parameters).sqrt().clamp(min=1.)[:,None,None]
   for p in parameters:p.grad.div_(den)
  opt.step()
 if R is not None:return mid.detach()
 return A.detach(),B.detach()
class Held:
 def __init__(self,d,role):
  self.d=d;self.ctxs=[]
  ids=np.flatnonzero(d.meta[:,1]==role)
  self.y=d.meta[ids,3].astype('i4');self.k=int(d.meta[:,3].max())+1
  n=len(ids);m=(n+23)//24
  rng=np.random.default_rng(1789)
  val=np.arange(m*24).reshape(m,24).T<n
  ordering=np.resize(rng.permutation(n),m*24).reshape(m,24).T
  self.back=np.flatnonzero(val.ravel())[np.argsort(ordering[val])]
  # Keep all clients in each batch, one padded tail removed before measuring.
  for start in range(0,m,16):
   self.ctxs.append(d.context(ids[ordering[:,start:start+16].ravel()]))
  ref=torch.cat([c['y'].view(24,-1) for c in self.ctxs],1).flatten()
  assert np.array_equal(take(ref)[self.back],self.y)
  self.who=np.broadcast_to(np.arange(24)[:,None],(24,m)).flatten()[self.back]
 @torch.no_grad()
 def scores(self,a,b,head,base=None):
  preds=[]
  for c in self.ctxs:
   y=logits(self.d,c,a,b,head,base)
   assert torch.isfinite(y).all()
   preds.append(y.argmax(1).view(24,-1))
  return take(torch.cat(preds,1).flatten())[self.back].astype('i2')
def subspace(d,seed,config):
 bank,A,B,head,_=config
 path=ROOT_REL/f'basis_{seed}.npz'
 if not path.exists():
  indices=np.flatnonzero(d.meta[:,1]==0)[:1024];assert len(indices)==1024
  gap=torch.zeros(2048,2048,device='cuda',requires_grad=True)
  for i in range(0,len(indices),64):
   c=d.context(indices[i:i+64])
   z=logits(d,c,A,B,head,(gap,))
   loss=F.cross_entropy(z,c['y'],reduction='sum')/1024.
   loss.backward()
  W=-take(gap.grad).astype('f8')
  U,s,V=scipy.linalg.svd(W,full_matrices=False,lapack_driver='gesdd')
  U=U[:,:32];V=V[:32]
  assert np.allclose(U.T@U,np.eye(32)) and np.allclose(V@V.T,np.eye(32))
  assert np.max(abs(W@V.T-U*s[:32]))<1.e-8
  writer(path,U=U.astype('f'),V=V.astype('f'),S=s[:32],ids=indices,ratio=float(s[:32]@s[:32]/(s@s)))
 m=b.load(path);assert np.all(d.meta[m['ids'],1]==0)
 return gpu32(m['U']),gpu32(m['V'])
def individual_otab(A,B,G):
 # Two Frobenius projections in FP64, select the lower residual per terminal.
 ad=A.double();bd=B.double();target=G.double()
 la=ad.transpose(1,2);rb=bd.transpose(1,2)
 aa=la@ad;bb=bd@rb
 ta=torch.linalg.solve(aa,la@target)
 tb=torch.linalg.solve(bb,bd@target.T).transpose(1,2)
 loss_b=(ad@ta-target).square().sum((1,2))
 loss_a=(tb@bd-target).square().sum((1,2))
 assert torch.isfinite(loss_b+loss_a).all()
 fixB=(loss_a<=loss_b)
 a=torch.where(fixB[:,None,None],tb.float(),A)
 b=torch.where(fixB[:,None,None],B,ta.float())
 return a,b,int(fixB.sum()),float(torch.minimum(loss_a,loss_b).mean())
def flex_retract(ai,bi):
 # W=mean(A_i B_i). Reduce its SVD to a 256x256 core. Each client
 # contributes the same number of training examples. s=1, rank=32.
 mat=take(ai).astype('f8').transpose(1,0,2).reshape(2048,256)
 bat=take(bi).astype('f8').reshape(256,2048).T
 q,r=scipy.linalg.qr(mat,mode='economic',check_finite=True)
 z,u=scipy.linalg.qr(bat,mode='economic',check_finite=True)
 core=r@u.T/len(ai)
 left,s,right=scipy.linalg.svd(core,full_matrices=False,lapack_driver='gesdd')
 out=q@left[:,:32];v=(s[:32,None]*right[:32])@z.T
 tail=np.linalg.norm(s[32:]);err=np.linalg.norm(core-(left[:,:32]*s[:32])@right[:32])
 if not np.isclose(err,tail,rtol=1e-8,atol=1.e-11):
  # A small discarded spectrum need not be accurately measurable relative
  # to the discarded part. Check the backward error in the original norm.
  n=len(s)
  scale=np.linalg.norm(core)
  assert scale>0 and np.isfinite(scale)
  e=n*np.finfo('f8').eps
  delta=np.linalg.norm(core-(left*s)@right)
  gram=max(np.linalg.norm(left.T@left-np.eye(n),ord=2),np.linalg.norm(right@right.T-np.eye(n),ord=2))
  alternate=scipy.linalg.svd(core,full_matrices=False,compute_uv=False,lapack_driver='gesvd')
  tail2=np.linalg.norm(alternate[32:])
  dsv=np.linalg.norm(s-alternate)
  # Require both decompositions to agree in norm, including the discarded tail.
  assert np.all(np.isfinite([delta,gram,err,tail,tail2,dsv]))
  assert delta/scale<=e and gram<=e and dsv/scale<=e
  assert abs(err-tail)<=delta+gram*tail+e*scale
  assert abs(err-tail2)<=e*scale and abs(err-tail)<=e*scale
  print('SVD-CHECK',TASK,_svd_id,scale,err,tail,tail2,delta,gram,dsv,e,flush=True)
 assert np.max(abs(out.T@out-np.eye(32)))<1.e-9
 return gpu32(out),gpu32(v),[float(tail),float(err),float(np.linalg.norm(s))]
def procrustes(ai,bi,a,b,t):
 # Our factors store the transposes of the left-acting LoRA convention.
 at,bt=ai.double(),bi.double()
 l,r=(at,a.double()) if t%2 else (bt.mT,b.double().T)
 cross=l.mT@r
 # SVD in FP64; enforce SO(r) including the reflection case.
 u,s,vh=np.linalg.svd(take(cross),full_matrices=False)
 u[:,:,-1]*=np.sign(np.linalg.det(u@vh))[:,None]
 z=torch.tensor(u@vh,dtype=torch.float64,device=ai.device)
 assert (torch.linalg.det(z)>0).all()
 eye=(z.mT@z-torch.eye(32,device=z.device)).abs().max().item()
 diff=((l@z-r).square().sum((1,2))-(l-r).square().sum((1,2))).max().item()
 aa=at@z;bb=z.mT@bt
 prod=((aa@bb)-(at@bt)).abs().max().item()
 assert eye<1.e-11 and prod<1.e-9 and diff<1.e-8
 return aa.float(),bb.float(),[eye,diff,prod]
def fitted_path(config,d,dev,seed,meth,opt,test=False):
 clock=time.perf_counter();bank,A,B,head,(owner,active,batches)=config
 path=next_path(seed,meth,opt) if not test else ROOT_REL/f'final_{meth}_{seed}.npz'
 stamp=path.with_suffix('.json')
 if stamp.exists():
  assert pdigest(path)==json.loads(stamp.read_text())['sha'];return
 lr=REF_RATES[meth]*MULT[opt]
 init=[sizebase(head)]
 a=A;b0=B;pin=None
 first=0.;ot=[];diag=[];roll=[];preds=[];sign=[]
 anchor=d.context(np.flatnonzero(d.meta[:,1]==0)[:32])
 with torch.no_grad():original=logits(d,anchor,A,B,head)
 if meth=='ffa':
  # Fold the common, initialized adapter into the frozen base, start the new factor at zero.
  pin=(A,B)
  a=gpu32(np.random.default_rng(202601+seed).uniform(-2048**-.5,2048**-.5,size=(2048,32)))
  b0=torch.zeros_like(B)
  init.append(SZ_A)
  check=logits(d,anchor,a,b0,head,pin)
 elif meth in ('avg','flex','rot'):
  check=logits(d,anchor,a,b0,head,pin)
 elif meth=='fedsb':
  a,b0=subspace(d,seed,config)
  middle=torch.zeros(32,32,device='cuda')
  pin=(A,B)
  init.append(SZ_AB)
  check=logits(d,anchor,a,middle@b0,head,pin)
 elif meth=='fedex':
  residual=torch.zeros(2048,2048,device='cuda')
  check=logits(d,anchor,A,B,head,(residual,))
 elif meth=='fedotab':
  La=A.repeat(24,1,1);Lb=B.repeat(24,1,1)
  check=logits(d,anchor,La[0],Lb[0],head)
 else:raise ValueError(meth)
 first=float((check-original).abs().max())
 assert first<5e-5 and torch.equal(check.argmax(1),original.argmax(1))
 for t,(ix,items) in enumerate(zip(active,batches),1):
  if meth in ('ffa','avg','flex','rot'):
   ai,bi=adam_local(d,head,items,a.repeat(8,1,1),b0.repeat(8,1,1),lr,flags=(int(meth!='ffa'),1),base=pin)
   if meth=='rot':
    ai,bi,proof=procrustes(ai,bi,a,b0,t)
    diag.append(proof)
   if meth=='flex':
    global _svd_id
    _svd_id=f"{seed}_{opt}_{int(test)}_{t}"
    a,b0,proof=flex_retract(ai,bi)
    diag.append(proof)
   elif meth=='ffa':
    assert torch.equal(ai,a.expand_as(ai))
    b0=bi.mean(0)
   else:a,b0=ai.mean(0),bi.mean(0)
   test_state=(a,b0,pin)
   unit=SZ_B if meth=='ffa' else SZ_AB
   up=[unit]*8;down=[unit]
   sign.append(hashfields(take(a),take(b0)))
  elif meth=='fedsb':
   rr=adam_local(d,head,items,a.repeat(8,1,1),b0.repeat(8,1,1),lr,base=pin,R=middle)
   middle=rr.mean(0)
   test_state=(a,middle@b0,pin)
   up=[SZ_R]*8;down=[SZ_R]
   sign.append(hasher(take(middle)))
  elif meth=='fedex':
   ai,bi=adam_local(d,head,items,a.repeat(8,1,1),b0.repeat(8,1,1),lr,base=(residual,))
   a=ai.mean(0);b0=bi.mean(0)
   merged=(ai@bi).mean(0)
   # A common broadcast contains ALL transmitted pairs, so recipients can reconstruct
   # the mean factors and accumulated exact residual, without a dense residual transfer.
   adjustment=merged-a@b0
   residual=residual+adjustment
   diag.append([float(adjustment.norm()),float((adjustment+a@b0-merged).abs().max())])
   test_state=(a,b0,(residual,))
   up=[SZ_AB]*8;down=[SZ_AB*8]
   sign.append(hashfields(take(a),take(b0),take(residual)))
  else:
   # First round full. Starting at round 2, freeze B first, then alternate.
   flags=(1,1) if t==1 else ((1,0) if t%2==0 else (0,1))
   ai,bi=adam_local(d,head,items,La[ix],Lb[ix],lr*(10 if flags==(1,0) else 1),flags)
   if flags[0]==0:assert torch.equal(ai,La[ix])
   if flags[1]==0:assert torch.equal(bi,Lb[ix])
   La[ix]=ai;Lb[ix]=bi
   G=(ai@bi).mean(0)
   up=[flags[0]*SZ_A+flags[1]*SZ_B]*8
   if t<24:
    La,Lb,count,error=individual_otab(La,Lb,G)
    ot.append((count,24-count,error))
    down=[SZ_A]*count+[SZ_B]*(24-count)
    test_state=(La,Lb,None)
   else:
    # Final global aggregation as in FedOTAB, count one transmission
    # of all eight factor pairs needed to reconstruct the exact aggregate.
    test_state=(A,torch.zeros_like(B),(G,))
    down=[8*SZ_AB]
   sign.append(hasher(take(G)))
  roll.append(comm(init if t==1 else [],up,down))
  if t==24 or test:
   ta,tb,tbase=test_state
   preds.append(dev.scores(ta,tb,head,tbase))
 values=np.array([confusion(dev.y,p,dev.k) for p in preds])
 if test:
  prev=b.load(next_path(seed,meth,opt))
  assert np.array_equal(prev['comm'],roll) and np.array_equal(prev['server'],sign)
  writer(path,predictions=preds,truth=dev.y,receiver=dev.who,metrics=values,comm=roll,server=sign)
 else:
  writer(path,validation=preds[0],vtruth=dev.y,metrics=values[-1],comm=roll,server=sign,
           otab=ot,residual=diag,owner=owner,active=active,batches=batches)
 dump(stamp,dict(sha=pdigest(path),task=TASK,seed=seed,method=meth,lr=lr,multiplier=MULT[opt],
   participation=hashfields(owner,active,batches),start_max_abs=first,
   split='test' if test else 'validation',metrics=list(map(float,values[-1])),seconds=time.perf_counter()-clock))
 print('FIT',TASK,seed,meth,opt,'test' if test else 'val',round(values[-1,0],6),round(time.perf_counter()-clock,2),flush=True)
if __name__=='__main__':
 d=Last(.14)
 if sys.argv[1]=='testone':
  dev=Held(d,2);config=prep(d,62001)
  for meth in ALGS[2:]:fitted_path(config,d,dev,62001,meth,0)
 elif sys.argv[1]=='sweep':
  dev=Held(d,2)
  for seed in map(int,sys.argv[2:]):
   config=prep(d,seed)
   for meth in ALGS[2:]:
    for opt in range(3):fitted_path(config,d,dev,seed,meth,opt)
