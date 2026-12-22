"""Systematic erasure coding for a 32 by 32 middle matrix. The ten measured
slots are a matched erasure experiment, not a physical-layer throughput claim.
The first k out of ten available datagrams determine one complete update.
"""
import zlib,struct,hashlib,functools,numpy as np
from rs_control import mat,invert,EXP
fmt=struct.Struct('<4sHHHHII4s')
assert fmt.size==24
@functools.lru_cache(None)
def weights(k):
 assert k in (3,6)
 t=EXP[(np.arange(10)[:,None]*np.arange(k))%255]
 g=mat(t,invert(t[:k]))
 assert np.array_equal(g[:k],np.eye(k,dtype='u1'))
 return g
@functools.lru_cache(None)
def recovery(k,rows):
 assert len(rows)==k and len(set(rows))==k
 return invert(weights(k)[list(rows)])
def header(t,j,k):
 return fmt.pack(b'SB10',t,j,k,10,32,32,b'v001')
def frame(a,t,k):
 assert a.shape==(32,32) and np.isfinite(a).all()
 buf=a.astype('<f4' if k==6 else '<f2').tobytes()
 pad=683*k-len(buf)
 assert pad in [1,2]
 src=np.frombuffer(buf+bytes(pad),dtype='u1').reshape(k,683)
 payload=np.concatenate([src,mat(weights(k)[k:],src)])
 out=[]
 for j,r in enumerate(payload):
  b=header(t,j,k)+r.tobytes()
  out.append(b+struct.pack('<I',zlib.crc32(b)))
 assert sum(len(v)+28 for v in out)==7390
 return tuple(out)
def received(packets,t,k):
 good=[]
 for j,x in enumerate(packets):
  if not x or len(x)!=711 or x[:24]!=header(t,j,k) or zlib.crc32(x[:-4])!=struct.unpack('<I',x[-4:])[0]:
   continue
  good.append(j)
  if len(good)==k:break
 if len(good)<k:return None
 raw=np.frombuffer(b''.join(packets[j][24:-4] for j in good),dtype='u1').reshape(k,683)
 src=mat(recovery(k,tuple(good)),raw)
 assert (src.ravel()[-(k//3):]==0).all()
 a=np.frombuffer(src.tobytes(),'<f4' if k==6 else '<f2',count=1024).reshape(32,32)
 return a.astype('f4')
def dispatch(a,state,t,k,m):
 # Only the stored matrix is used to initialize a client missing a full snapshot.
 packets=frame(a,t,k)
 assert state.shape==(24,32,32) and m.shape==(24,10)
 assert ((m==0)|(m==1)).all()
 digest=hashlib.sha256(b''.join(packets)).hexdigest()
 used=np.zeros(24,'?')
 decoded={}
 next_=state.copy()
 for i,row in enumerate(m):
  key=tuple(row)
  if key not in decoded:
   decoded[key]=received([z if flag else None for z,flag in zip(packets,row)],t,k)
  x=decoded[key]
  if x is None:continue
  next_[i]=x;used[i]=True
 assert np.array_equal(used,m.sum(1)>=k)
 assert np.array_equal(next_[~used],state[~used])
 expected=a.astype('f4' if k==6 else 'f2').astype('f4')
 assert np.all(next_[used]==expected)
 return next_,digest,used
def check():
 a=np.random.default_rng(1221).normal(size=(32,32)).astype('f4')
 for k in (3,6):
  v=a.astype('f4' if k==6 else 'f2').astype('f4')
  pk=frame(a,1,k)
  totals=[0,0]
  for j in range(1024):
   intake=[p if (j>>b)&1 else None for b,p in enumerate(pk)]
   x=received(intake,1,k)
   enough=j.bit_count()>=k
   assert enough==(x is not None)
   if enough:assert np.array_equal(x,v)
   totals[int(enough)]+=1
  assert received(pk,2,k) is None
  bad=list(pk[:k]);bad[0]=bad[0][:-1]+bytes([bad[0][-1]^1])
  assert received(bad,1,k) is None
  print('RS(10,%d)' % k,totals,'all masks verified')
if __name__=='__main__':check()
