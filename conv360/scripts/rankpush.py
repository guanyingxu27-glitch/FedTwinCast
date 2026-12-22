"""Development uplink. Rank-revealing compression of 32 by 2048 client updates.
A 16-bit left frame and block quantized right coordinates travel in a fixed-width
packet. An optional private residual is kept for the next participation only.
"""
from uplink import *
@dataclass(frozen=True)
class Spectral:
 k:int
 bits:int
 residual:float
 def __post_init__(self):
  assert self.k in (2,3,4,5,6,7,8) and self.bits in (1,2,4)
  assert 0<=self.residual<=1.
  assert self.k*(64+256*self.bits+64)<=3200
class Frame:
 def __init__(self,sel):
  self.k=sel.k
  self.low=LowBit(sel.k*64,sel.bits)
  self.amount=64*self.k+self.low.amount
 @torch.no_grad()
 def compress(self,z):
  assert tuple(z.shape)==(8,32,2048)
  # Decompose the local update, without communicating example-level features.
  a=z.double()
  cov=take(torch.bmm(a,a.transpose(-1,-2)))
  eig,U=np.linalg.eigh(cov)
  v=U[:,:,-self.k:][:,:,::-1].copy()
  r=np.argmax(abs(v),axis=1)
  v*=np.where(np.take_along_axis(v,r[:,None,:],1)<0,-1.,1.)
  u=gpu32(np.ascontiguousarray(v)).half().contiguous()
  coeff=torch.bmm(u.float().transpose(-1,-2),z)
  bits=self.low.encode(coeff.reshape(8,32,-1))
  send=torch.cat([u.view(torch.uint8).reshape(8,-1),bits],1).contiguous()
  assert send.shape==(8,self.amount)
  return send,float(eig[:,-self.k:].sum())
 @torch.no_grad()
 def decode(self,buf,check):
  assert buf.dtype==torch.uint8 and buf.shape==(8,self.amount)
  f=buf[:,:64*self.k].contiguous().view(torch.float16).reshape(8,32,self.k).float()
  body=buf[:,64*self.k:].contiguous()
  c=self.low.unpack(body)
  out=torch.bmm(f,c.reshape(8,self.k,2048))
  if check:
   raw=take(buf)
   u=raw[:,:64*self.k].copy().view('<f2').reshape(8,32,self.k).astype('f4')
   assert np.max(np.abs(u.transpose(0,2,1)@u-np.eye(self.k)))<.001
   self.low.reference(raw[:,64*self.k:].tobytes(),c)
   np.testing.assert_allclose(u@take(c).reshape(8,self.k,2048),take(out),atol=2e-7,rtol=2e-6)
  return out
class RankPush:
 def __init__(self,B,eta,sel):
  self.server=Server(B,eta);self.code=Frame(sel)
  self.u=sel;self.res=torch.zeros((24,32,2048),device='cuda')
  self.metrics=[];self.comm=[]
 def push(self,eta,delta,active):
  self.server.opt.param_groups[0]['lr']=float(eta)
  z=delta+self.u.residual*self.res[active]
  data,captured=self.code.compress(z)
  decoded=self.code.decode(data,len(self.comm)%60==0 or len(self.comm)==359)
  raw=take(data).tobytes()
  assert len(raw)==8*self.code.amount
  self.comm.append(hashlib.sha256(raw).hexdigest())
  rem=z-decoded
  self.res[active]=rem
  self.metrics.append([*take(torch.stack([q.square().sum() for q in (delta,z,rem,decoded)])).tolist(),captured])
  return self.server.push(decoded)
