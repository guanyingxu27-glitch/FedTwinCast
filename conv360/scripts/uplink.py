"""Independent upload-compression extension. Decoder, gain test and cache are unchanged.
The only client memory added here is a residual of the client gradient quantizer.
The server receives packed coefficients, never examples or per-example features.
"""
from viewtrain import *
from dataclasses import dataclass
@dataclass(frozen=True)
class Choice:
 k:int
 bits:int
 span:str
 update:str='basis'
 residual:float=1.
 def __post_init__(self):
  assert self.k in (160,320,512,640) and self.bits in (1,2,4)
  assert self.span in ('pca','class','basis')
  assert self.update in ('basis','lift') and 0.<=self.residual<=1.
def signed(a):
 # Pin the arbitrary sign of each selected column.
 r=np.argmax(np.abs(a),axis=0);u=a[r,np.arange(a.shape[1])]
 return a*np.where(u<0,-1.,1.)
def select_basis(view,kind,k):
 d=view.d
 ids=np.flatnonzero(d.meta[:,1]==0)
 width={'q15':1536,'q30':2048}[SZ]
 raw=take(view.dev['phi'][ids,:width]).astype('f8')
 assert np.min(np.linalg.norm(raw,axis=1))>.999
 cov=raw.T@raw
 if kind=='class':
  y=d.meta[ids,3].astype(int);Y=np.eye(1+int(y.max()))[y]
  # A shrinkage estimate of discriminative directions in the common source set.
  # Fixed before any current-round examples become available.
  U=scipy.linalg.solve(cov+np.eye(width),raw.T@(Y-Y.mean(0)),assume_a='pos')
  U/=np.sqrt(np.sum(U*U))*max(1.,np.sqrt(len(U.T)/64.))
  cov+=U@U.T*np.trace(cov)
 elif kind=='basis':
  # Reuse the tied residual's class directions as a prior.
  y=d.meta[ids,3].astype(int)
  U=raw.T@take(view.dev['code'])[y].astype('f8')
  U/=np.linalg.norm(U)
  cov+=U@U.T*np.trace(cov)
 else:assert kind=='pca'
 _,p=scipy.linalg.eigh(cov,subset_by_index=[width-k,width-1],driver='evr')
 x=signed(p[:,::-1]).T
 assert np.max(np.abs(x@x.T-np.eye(k)))<1.e-7
 msg=x.astype('<f2',order='C').tobytes()
 v=np.frombuffer(msg,dtype='<f2').reshape(k,width).astype('f4')
 assert np.max(abs(v@v.T-np.eye(k)))<.001
 return F.pad(gpu32(v),(0,2048-width)),msg

class LowBit:
 def __init__(self,k,bits):
  assert k%32==0
  self.k=k;self.bits=bits;self.level=(1<<bits)-1
  self.g=64 if k%64==0 else 32
  self.step=8//bits
  self.amount=32*k//self.step+2*32*k//self.g
  self.shifts=torch.arange(0,8,bits,device='cuda',dtype=torch.int32)
 @torch.no_grad()
 def encode(self,y):
  assert y.shape==(8,32,self.k)
  f=y.reshape(8,-1,self.g)
  if self.bits==1:
   code=f>=0;scale=f.abs().mean(-1)
  else:
   rms=(f*f).mean(-1,keepdim=True).sqrt()
   unit=(rms*(.5 if self.bits==2 else .167)).clamp_min(2.**-24)
   for j in range(3):
    code=torch.round(.5*(f/unit+self.level)).clamp_(0,self.level)
    q=code*2.-self.level
    unit=((q*f).sum(-1,keepdim=True)/q.square().sum(-1,keepdim=True)).clamp_min(0.)
   scale=unit.squeeze(-1)
  s=scale.contiguous().half().view(torch.uint8)
  c=code.to(torch.int32).reshape(8,-1,self.step)
  v=((c<<self.shifts).sum(-1)).to(torch.uint8)
  msg=torch.cat([v,s],1).contiguous()
  assert msg.shape==(8,self.amount)
  return msg
 @torch.no_grad()
 def unpack(self,msg):
  # Everything below is recoverable from each fixed-width packet.
  assert msg.dtype==torch.uint8 and msg.shape==(8,self.amount)
  k=32*self.k//self.step
  signs=((msg[:,:k].to(torch.int32).unsqueeze(-1)>>self.shifts)&self.level).float()
  codes=signs.reshape(8,-1,self.g)*2.-self.level
  scale=msg[:,k:].contiguous().view(torch.float16).float().unsqueeze(-1)
  received=(codes*scale).reshape(8,32,self.k)
  return received
 def reference(self,buf,x):
  k=32*self.k//self.step
  data=np.frombuffer(buf,dtype='u1').reshape(8,-1)
  steps=np.arange(0,8,self.bits)
  lev=(data[:,:k,None]>>steps)&self.level
  v=lev.reshape(8,-1,self.g)*2.-self.level
  s=data[:,k:].copy().view('<f2').astype('f4')
  value=v*s[:,:,None]
  assert np.array_equal(value.reshape(8,32,self.k),take(x))

class Communicator:
 def __init__(self,B,eta,choice,packed):
  self.u=choice;self.ini=B
  self.V,bits=packed
  self.msg=bits
  self.code=LowBit(choice.k,choice.bits)
  anchor=torch.zeros((32,choice.k),device='cuda') if choice.update=='basis' else B
  self.server=Server(anchor,eta)
  self.res=torch.zeros((24,32,choice.k),device='cuda')
  self.metrics=[];self.comm=[]
 def push(self,eta,delta,active):
  self.server.opt.param_groups[0]['lr']=float(eta)
  coords=delta@self.V.T
  before=coords+self.res[active]*self.u.residual
  data=self.code.encode(before)
  decoded=self.code.unpack(data)
  # Exact packets kept as digests. Verify the CPU receiver at first, last
  # and each 60th round without ever using the unquantized message to train.
  raw=take(data).tobytes();assert len(raw)==8*self.code.amount
  if (len(self.comm)+1)%60==0 or not self.comm:self.code.reference(raw,decoded)
  self.comm.append(hashlib.sha256(raw).hexdigest())
  rem=before-decoded
  self.res[active]=rem
  self.metrics.append(take(torch.stack([q.square().sum() for q in (delta,coords,before,rem,decoded)])))
  if self.u.update=='lift':return self.server.push(decoded@self.V)
  return self.ini+self.server.push(decoded)@self.V
