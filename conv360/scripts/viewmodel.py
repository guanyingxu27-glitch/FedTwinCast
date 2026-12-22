"""Paired-readout LoRA. Every implementation uses the same adapter site, 
canonical class directions and fixed input descriptors; every adaptation 
method sees the same score function of its own effective projection matrix.
"""
from mview import *
from dataclasses import dataclass
import scipy.linalg
from copy import copy
@dataclass(frozen=True)
class Branch:
 # Gain and interpolation here refer to the readout, not to packet gains.
 mix: float
 gain: float
 smooth: float=0.
 def __post_init__(self):
  assert 0.<self.mix<=1. and self.gain>=0. and 0.<=self.smooth<1.
def mac(x,a,bt=None):
 # Apply the actual local low-rank term to all fixed class queries.
 y=x@a
 return y if bt is None else y@bt
class Joint:
 def __init__(self,d,seed,branch,held=False):
  self.d=d;self.seed=seed;self.branch=branch
  self.dev=read(seed)
  if held:
   checklock()
   tmp=read(seed,True)
   assert torch.equal(tmp['queries'],self.dev['queries'])
   for key in ('orig','phi','prior','fused'):
    mask=d.meta[:,1]==3
    self.dev[key][mask]=tmp[key][mask]
  self.code=self.dev['queries']
  self.held=held
  self.cost=json.loads(cmeta(seed).read_text())['bytes']
  self.fitref=json.loads(cmeta(seed).read_text())['shared']
  self.regs=None
 def batch(self,ix):
  return dict(self.d.context(ix),index=ix)
 def logits(self,d,c,a,bt,head,base=None):
  assert d is self.d
  ix=c['index']
  vals=logits(d,c,a,bt,head,base)
  br=self.branch
  z=br.mix*vals+(1.-br.mix)*self.dev['fused'][ix]
  if br.gain==0:return z
  xa=mac(self.code,a)
  phi=self.dev['phi'][ix]
  if bt.ndim==3:
   p=torch.bmm(phi.reshape(len(bt),-1,2048),bt.transpose(1,2))
   u=(p@xa.transpose(-1,-2)).reshape(len(ix),-1)
  else:u=(phi@bt.T)@xa.T
  if base is not None:
   if len(base)==1:
    # FedEx residual or complete FedOTAB aggregate.
    u=u+phi@(self.code@base[0]).T
   else:
    # The initial folded term equals the subtraction point.
    u=u+self.dev['prior'][ix]
  return z+br.gain*(u-self.dev['prior'][ix])
 def full(self,d,c,A,B,head):
  return self.logits(d,c,A,B,head)
 def local(self,A,head,start,indices,eta=.04):
  z=start.detach()
  assert indices.shape==(2,8,8)
  for ids in indices:
   c=self.batch(ids.flatten())
   z=z.detach().requires_grad_()
   ans=self.full(self.d,c,A,z,head)
   loss=F.cross_entropy(ans,c['y'],reduction='none',label_smoothing=self.branch.smooth).reshape(8,8).mean(1)
   grad,=torch.autograd.grad(loss.sum(),z)
   scale=torch.linalg.vector_norm(grad,dim=(1,2),keepdim=True).clamp_min(1.)
   z=z.detach()-eta*grad/scale
  return (start.detach()-z)/(2*eta)
 def adam(self,d,head,indices,A,B,lr,flags=(1,1),base=None,R=None):
  assert A.shape==(8,SZ_A//128,32) and B.shape==(8,32,2048)
  if R is not None:
   mid=R.repeat(8,1,1).detach().requires_grad_();parameters=[mid]
  else:
   A=A.detach().clone().requires_grad_(bool(flags[0]))
   B=B.detach().clone().requires_grad_(bool(flags[1]))
   parameters=[p for p in [A,B] if p.requires_grad]
  opt=torch.optim.AdamW(parameters,lr=lr,weight_decay=.01)
  for idx in indices:
   c=self.batch(idx.ravel())
   q=self.logits(d,c,A,mid@B if R is not None else B,head,base)
   loss=F.cross_entropy(q,c['y'],reduction='none',label_smoothing=self.branch.smooth).reshape(8,8).mean(1)
   opt.zero_grad(set_to_none=True);loss.sum().backward()
   with torch.no_grad():
    den=sum(x.grad.square().sum((1,2)) for x in parameters).sqrt().clamp(min=1.)[:,None,None]
    for p in parameters:p.grad.div_(den)
   opt.step()
  if R is not None:return mid.detach()
  return A.detach(),B.detach()
 def subspace(self,A,B,head):
  # Initialization data only. Recompute for the chosen loss and prediction function.
  d=self.d
  indices=np.flatnonzero(d.meta[:,1]==0)[:1024];assert len(indices)==1024
  gap=torch.zeros(len(A),2048,device='cuda',requires_grad=True)
  for i in range(0,len(indices),64):
   c=self.batch(indices[i:i+64])
   z=self.logits(d,c,A,B,head,(gap,))
   loss=F.cross_entropy(z,c['y'],reduction='sum',label_smoothing=self.branch.smooth)/1024.
   loss.backward()
  W=-take(gap.grad).astype('f8')
  U,s,V=scipy.linalg.svd(W,full_matrices=False,lapack_driver='gesdd')
  U=U[:,:32];V=V[:32]
  assert np.allclose(U.T@U,np.eye(32)) and np.allclose(V@V.T,np.eye(32))
  assert np.max(abs(W@V.T-U*s[:32]))<1.e-8
  return gpu32(U),gpu32(V),float(s[:32]@s[:32]/(s@s))
 def calibration(self,bank,A,B,head):
  # As in the original protocol. Keep the same input metric. Recompute
  # block sensitivities for the new predictor with source probes only.
  d=self.d;gen=torch.Generator(device='cuda');gen.manual_seed(190013)
  wc=torch.zeros(8,device='cuda',dtype=torch.float64)
  src=np.flatnonzero(d.meta[:,1]==0)[:1536]
  for i in range(0,len(src),64):
   c=self.batch(src[i:i+64])
   bt=B.repeat(len(c['y']),1,1).requires_grad_()
   vals=self.full(d,c,A,bt,head)
   p=vals.detach().softmax(1)
   for k in range(3):
    z=p.sqrt()*(2*torch.randint(0,2,p.shape,device='cuda',generator=gen)-1)
    z-=p*z.sum(1,keepdim=True)
    grad,=torch.autograd.grad((vals*z).sum(),[bt],retain_graph=k<2)
    wc+=grad.reshape(len(grad),32,8,256).double().square().sum((0,1,3))
  w=take(wc/wc.mean())
  assert (w>0).all() and np.isfinite(w).all() and abs(w.sum()-8)<1e-12
  obj=copy(bank);obj.weight=w
  return obj
 @torch.no_grad()
 def demo(self,A,B,head):
  # Numerical test of the low-rank paths against a single materialized dense matrix.
  ix=np.flatnonzero(self.d.meta[:,1]==0)[:96]
  c=self.batch(ix);d=self.d
  D=B+.005*torch.sin(torch.arange(B.numel(),device=B.device).reshape(B.shape).float())
  H=A@D
  L=logits(d,c,A,torch.zeros_like(B),head,(H,))
  b=self.branch
  expected=b.mix*L+(1.-b.mix)*self.dev['fused'][ix]+b.gain*((self.dev['phi'][ix]@H.T)@self.code.T-self.dev['prior'][ix])
  vals=[]
  for a,bt,base in [(A,D,None),(A,D-B,(A,B)),(A,torch.zeros_like(B),(H,)),(A.repeat(8,1,1),D.repeat(8,1,1),None)]:
   g=self.logits(d,c,a,bt,head,base)
   assert (g-expected).abs().max()<.001 and torch.isfinite(g).all()
   vals.append(float((g-expected).abs().max()))
  return vals
class Record:
 def __init__(self,d,role,cached=False):
  self.role=role
  self.ids=np.flatnonzero(d.meta[:,1]==role)
  self.y=d.meta[self.ids,3].astype('i4')
  self.k=int(d.meta[d.meta[:,1]==0,3].max())+1
  self.d=d
  self.ctxs=None
  if cached:self.ctxs=list(self.chunks())
 def chunks(self):
  for lo in range(0,len(self.ids),256):
   ix=self.ids[lo:lo+256]
   yield dict(self.d.context(ix),index=ix)
 @torch.no_grad()
 def evaluate(self,view,a,bt,head,base=None):
  assert self.role!=3 or view.held
  stats=[]
  for c in self.ctxs if self.ctxs else self.chunks():
   z=view.logits(self.d,c,a,bt,head,base)
   stats.append(torch.stack([z.argmax(1).float(),F.cross_entropy(z,c['y'],reduction='none')],1))
  array=take(torch.cat(stats))
  out=array[:,0].astype('i2')
  loss=array[:,1]
  assert np.isfinite(loss).all() and len(out)==len(self.ids)
  return np.r_[confusion(self.y,out,self.k),loss.astype('f8').mean()],out,loss
