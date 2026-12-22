"""TMC broadcast trace and independent wire decoders. Runs only on the designated AutoDL host."""
import os,sys,time,json,hashlib,math,struct,zlib,itertools
from pathlib import Path
from dataclasses import dataclass,replace
import numpy as np
import baseline as b
import dual
import quadratic as qd
from feedback import arr_digest,dump
ROOT=Path(__file__).resolve().parent.parent
assert ROOT==Path('/root/tmc190')
TASK=os.environ['TMC_TASK']
O=ROOT/'tasks'/TASK
ALL=qd.bits(10)
IDS=np.arange(1024)
EYE=np.eye(10)
PH=1<<np.arange(10)
RHO=.75
GAM=.25
NS=(62001,62002,62003,62004,62005,62006)
RULES=['baseline','mean','full','singleton','fedtwincast']
def pdigest(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def wb(x,w):
 return np.einsum('...gij,...gij,g->...',x,x,w)
def rgb(prev,mask):return b.advance(prev,b.index(mask).astype('i4'),b.LOST)
def links():
 z=b.load(ROOT/'data/panels.npz')
 return z['train'],z['mask'].astype('i4'),list(z['name'])
def pre_prior(training):
 assert training.ndim in (3,4) and training.shape[-2:]==(400,10)
 return b.smooth_prior(b.index(training.reshape(-1,400,10)))
def taskbank(seed):
 assert seed in NS
 obj=b.bank(seed)
 assert obj.C.shape==(25,8,32,256) and not obj.C[0].any() and min(obj.weight)>0
 assert abs(sum(obj.weight)-8.)<1.e-12
 return obj
def orig(bank,prior):
 h=b.History(bank,b.CFG,prior)
 plans=[]
 for C in bank.C[1:]:
  plan=h.release(C,False)
  h.observe(None)
  plans.append(plan)
 return plans
def pack_plans(path,plans):
 z={k:np.stack([getattr(p,k) for p in plans]) for k in vars(plans[0])}
 assert all(v.dtype.kind!='O' for v in z.values())
 bpath=path.with_suffix('.partial')
 with bpath.open('wb') as f:np.savez(f,**z)
 bpath.replace(path)
def load_plans(path):
 z=b.load(path)
 return [b.Message(**{k:v[i] for k,v in z.items()}) for i in range(len(z['Q']))]
@dataclass
class Packet:
 block:np.ndarray
 col:np.ndarray
 pos:np.ndarray
 Q:np.ndarray
 A:np.ndarray
 l:np.ndarray
 d:np.ndarray
 here:list
 @classmethod
 def parse(cls,frames,t):
  assert len(frames)==10 and sum(len(x)+28 for x in frames)==8432
  ids=[];pos=[];q=[];a=[];l=[];d=[]
  for j,f in enumerate(frames):
   nr,_=dual.parse(f,t,j+1,b.VER)
   assert nr==b.PAID[j]
   for k in range(28,len(f),192):
    r=f[k:k+192];ids.append(r[0]);pos.append(j)
    l.append(list(r[1:13]));d.append([0]+list(r[13:24]))
    z=np.frombuffer(r,'i1',32,24).astype('f8')
    q.append(z/np.sqrt(np.dot(z,z)))
    scale=np.frombuffer(r,'<f2',4,56).astype('f8')
    codes=np.frombuffer(r,'u1',128,64).astype('i4')
    v=np.column_stack([codes>>4,codes&15]).reshape(4,64)
    assert v.max()<=14 and np.min(scale)>0
    a.append(((v-7)*scale[:,None]).reshape(256))
  assert len(set(ids))==len(ids)==41
  g,i=np.divmod(ids,32)
  return cls(g,i,np.array(pos),np.array(q),np.array(a),np.array(l).T/127.,np.array(d).T/255.,[(k,np.flatnonzero(g==k)) for k in range(8) if k in g])
 def equal(self,p,labels=None):
  np.testing.assert_array_equal(self.block,p.g)
  np.testing.assert_array_equal(self.col,p.i)
  np.testing.assert_array_equal(self.pos,p.start-1)
  np.testing.assert_array_equal(self.A,p.m[p.g,p.i])
  np.testing.assert_array_equal(self.Q,p.Q[p.g,:,p.i])
  if labels is None:labels=np.arange(12)
  for k in labels:
   np.testing.assert_allclose(self.l[k],p.lam[k,p.g,p.i],rtol=0,atol=2e-16)
   np.testing.assert_allclose(self.d[k],p.delta[k,p.g,p.i],rtol=0,atol=2e-16)
 def forward(self,st,mask):
  X,V,r=st
  # All atoms of a release share the same frozen prediction.
  pred=X+RHO*V
  inc=np.zeros_like(X)
  for g,j in self.here:
   q=self.Q[j]
   u=self.l[r][:,j,None]*self.A[j]-self.d[r][:,j,None]*(q@pred[:,g])
   inc[:,g]=q.T@(mask[:,self.pos[j],None]*u)
  return pred+inc,RHO*V+GAM*inc,rgb(r,mask)
 def oper(self,groups,mask):
  # Retain original coefficient codes from the sent frame, never a future mask.
  return [(k,self.Q[idx],self.A[idx],self.l[groups][:,idx]*mask[:,self.pos[idx]],self.d[groups][:,idx]*mask[:,self.pos[idx]]) for k,idx in self.here]
def run_states(frames,t,old,mask,keepV=False):
 X,V,r=old;n=len(r)
 out=[]
 for i in range(n):
  f=[u if m else None for u,m in zip(frames,mask[i])]
  x,v,k,c=b.sparse_payload(f,t,b.CFG,X[i],V[i],r[i])
  assert c==np.dot(b.PAID,mask[i]) and k==b.index(mask[i])
  out.append((x,v if keepV else None,k or int(b.LOST[r[i]])))
 return np.stack([a[0] for a in out]),(np.stack([a[1] for a in out]) if keepV else None),np.array([a[2] for a in out])
def reverse(packets,obs,now,target):
 # Only prior decoded frames, their recovered bitmaps, the proposed original frame,
 # and the new target enter. Repeated full histories are replayed once.
 assert len(packets)==obs.shape[1] and obs.shape[2]==10
 keys=obs@PH
 _,ix,inv,cnt=np.unique(keys,axis=0,return_index=True,return_inverse=True,return_counts=True)
 inv=inv.reshape(-1);seen=obs[ix];n=len(ix)
 r=np.zeros(n,dtype='i4');by=[[] for _ in range(8)]
 for k,frame in enumerate(packets):
  for g,q,a,l,d in frame.oper(r,seen[:,k]):
   by[g].append((q,a,l,d))
  r=rgb(r,seen[:,k])
 x=np.zeros((n,41,256));y=np.zeros((41,256));ids=[]
 for g,j in now.here:
  q=now.Q[j];y[j]=q@target[g]
  left=np.broadcast_to(q,(n,*q.shape));right=RHO*left
  out=np.zeros((n,len(j),256))
  # Missing blocks attenuate the velocity, even when no record is received.
  occurrence=len(by[g])-1
  for old in reversed(packets):
   if (old.block==g).any():
    Q,A,L,D=by[g][occurrence];occurrence-=1
    pi=(left+GAM*right)@Q.T
    out+=(pi*L[:,None,:])@A
    left=left-(pi*D[:,None,:])@Q
   right=RHO*(left+right)
  assert occurrence==-1
  x[:,j]=out
  ids.append((g,j,q@q.T))
 assert not np.any(x[r==0])
 return qd.Projected(y-x,x,np.zeros((n,41,41)),r,cnt.astype('f8'),y,ids),inv,ix
def ordinary(seed):
 t0=time.perf_counter()
 dest=O/f'plans_{seed}.npz';stamp=O/f'plans_{seed}.json'
 if stamp.is_file():
  assert pdigest(dest)==json.loads(stamp.read_text())['file'];return
 obj=taskbank(seed)
 plans=orig(obj,pre_prior(links()[0]))
 h=hashlib.sha256()
 for t,p in enumerate(plans,1):
  f=b.encode(p,t)
  Packet.parse(f,t).equal(p)
  for r in f:h.update(r)
 pack_plans(dest,plans)
 dump(stamp,dict(task=TASK,seed=seed,source=pdigest(O/f'train_{seed}.json'),wire=h.hexdigest(),file=pdigest(dest),elapsed=time.perf_counter()-t0,prior='15x24 disjoint calibration sequences x 400 ten-packet windows',versions=len(plans)))
 print('ORIGINAL',TASK,seed,h.hexdigest()[:14],round(time.perf_counter()-t0,2),flush=True)
if __name__=='__main__':
 for v in sys.argv[1:]:ordinary(int(v))
