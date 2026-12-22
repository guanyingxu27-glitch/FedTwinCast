"""Three *matched-budget adaptations*. No upstream tasks are claimed as reproduced.
Systematic RS stripes share public row geometry. Time-scale differences require
a completely decoded reference. Lossy partial components are used for the
low-rank absolute comparator, never to mark a differential reference as valid.
"""
from panels import *
import rs_control as rs
from functools import lru_cache
from scipy.special import gammaln
from cell_inputs import FULL,PAID
REPORT_V=(8,16,24)
LINKS=('svd_rs','mtdc_rs','tq_mse')
I8=(1,1,3,6,6,6,6,6)
def msg(t,j,kind,total,body):
 a=struct.pack('<HHHBB',1,t,kind,j+1,total)
 return a+struct.pack('<I',zlib.crc32(a+body))+body
def record(C):
 assert C.shape==(8,32,256)
 U,S,VT=np.linalg.svd(C,full_matrices=False)
 Q,q=b.quant_dir(U)
 ix=np.argsort(-S.reshape(-1),kind='stable')[:35]
 g,c=np.divmod(ix,32)
 y,scale,code=b.quant4((S[g,c,None]*VT[g,c]))
 v=(code+7).astype('u1')
 pairs=v[:,::2]*16+v[:,1::2]
 rows=[]
 for k in range(35):
  header=struct.pack('<B23x',int(ix[k]))
  block=header+Q[g[k],:,c[k]].astype('i1').tobytes()+scale[k].astype('<f2').tobytes()+pairs[k].tobytes()
  assert len(block)==192
  rows.append(block)
 return rows
def rsencode(C,t,ref):
 rows=record(C);frames=[];k=0
 for j,n in enumerate(I8):
  body=struct.pack('<IIII',ref,n,32,35)+b''.join(rows[k:k+n]);k+=n
  frames.append(msg(t,j,191 if not ref else 192,8,body))
 ext=rs.parity(frames,t)
 assert sum(map(len,ext))+280==9584
 return ext
def rsdecode(receipt):
 B=np.zeros((8,32,256))
 if not receipt:return B
 x=np.frombuffer(b''.join([receipt[k] for k in sorted(receipt)]),'u1').reshape(-1,192)
 ids=x[:,0]
 assert len(set(map(int,ids)))==len(x)
 Q=x[:,24:56].view('i1').astype('f8')
 Q/=np.linalg.norm(Q,axis=-1,keepdims=True)
 s=x[:,56:64].copy().view('<f2').astype('f8')
 v=x[:,64:]
 vec=(np.stack((v>>4,v&15),axis=2).astype('f8').reshape(-1,4,64)-7)*s[...,None]
 for g in np.unique(ids//32):
  keep=(ids//32==g)
  B[g]=Q[keep].T@vec[keep].reshape(-1,256)
 return B
def reference(t):
 x=(t-1)%12
 return 0 if x==0 else (t-4 if x in (4,8) else t-1)
@lru_cache(None)
def rotation():
 M=np.random.default_rng(1789).normal(size=(256,256))
 Q,R=np.linalg.qr(M)
 Q*=np.sign(np.diag(R))[None,:]
 assert np.max(abs(Q.T@Q-np.eye(256)))<1e-12
 return Q
# E|u_1| for a point drawn uniformly from S^255.
CENTRE=math.exp(gammaln(128)-gammaln(128.5)-.5*math.log(math.pi))
def tqencode(C,t):
 X=C.reshape(256,256)
 length=np.linalg.norm(X,axis=1)
 assert np.max(length)<65504
 u=length.astype('<f2').view('u1').reshape(-1,2)
 Y=np.divide(X,length[:,None],out=np.zeros_like(X),where=length[:,None]>0)@rotation()
 rows=np.c_[u,np.packbits(Y>=0,axis=1)]
 packets=[];start=0
 for j,n in enumerate([26]*6+[25]*4):
  content=struct.pack('<IIII',start,n,256,1789)+rows[start:start+n].tobytes()
  packets.append(msg(t,j,193,10,content));start+=n
 assert sum(map(len,packets))+280==9264 and start==256
 return packets
def tqdecode(packets,t):
 ret=np.zeros((256,256));owners=[]
 for j,r in enumerate(packets):
  assert struct.unpack('<HHHBB',r[:8])==(1,t,193,j+1,10)
  assert struct.unpack('<I',r[8:12])[0]==zlib.crc32(r[:8]+r[12:])
  start,n,D,seed=struct.unpack('<IIII',r[12:28])
  buf=np.frombuffer(r[28:],'u1').reshape(n,34)
  scale=buf[:,:2].copy().view('<f2').astype('f8')
  ret[start:start+n]=(2*np.unpackbits(buf[:,2:],axis=1).astype('f8')-1)*CENTRE*scale
  owners.extend([j]*n)
 return (ret@rotation().T).reshape(8,32,256),np.array(owners).reshape(8,32)
class Down:
 def __init__(self,bank,extra=False):
  self.bank=bank
  self.rows=[];self.wire=[];self.reconstruction=[None];self.T=[]
  self.code_cache={};self.transcript=hashlib.sha256()
  for t,C in enumerate(bank.C[1:],1):
   ref=reference(t)
   diff=C-self.reconstruction[ref] if ref else C
   u=rsencode(C,t,0);v=rsencode(diff,t,ref) if ref else u;z=tqencode(C,t)
   if t==1 and extra:rs.present(u[:8],t)
   d=rs.recover(v,8,t)
   assert len(d)==35
   self.reconstruction.append(rsdecode(d)+(self.reconstruction[ref] if ref else 0.))
   self.T.append(tqdecode(z,t))
   self.wire.append((u,v,z))
   for pkt in (u,v,z):
    for datagram in pkt:self.transcript.update(datagram)
  self.code_cache={}
 def read(self,t,scheme,code):
  key=(t,scheme,code)
  if key in self.code_cache:return self.code_cache[key]
  p=self.wire[t-1][scheme]
  available=ALL[code].astype('i4')
  q=rs.recover([f if ok else None for f,ok in zip(p,available)],8,t)
  assert len(q)==rs.usable(available,8).sum()
  assert all(row==p[i][28+192*j:28+192*(j+1)] for (i,j),row in q.items())
  if len(q)==35 and scheme==1:ret=(None,True,35)
  elif scheme==0:ret=(rsdecode(q),len(q)==35,len(q))
  else:ret=(None,False,len(q))
  if len(self.code_cache)>520:self.code_cache.clear()
  self.code_cache[key]=ret
  return ret
 def stream(self,rsflags,tqflags):
  clients=rsflags.shape[0];shape=(clients,8,32,256)
  alive=np.zeros((clients,25),bool);alive[:,0]=1;latest=np.zeros(clients,'i4')
  C=np.zeros(shape);H=np.zeros(shape);P=np.zeros(shape)
  for t in range(1,25):
   r=reference(t);received=rsflags[:,t-1].astype('i4')@PH
   used=np.zeros(clients,'i4')
   for word in np.unique(received):
    a=received==word
    amount,full,k=self.read(t,0,int(word))
    C[a]=amount;used[a]=k
    _,complete,_=self.read(t,1,int(word))
    assert full==complete
    ok=a&alive[:,r]&complete
    if ok.any():H[ok]=self.reconstruction[t];alive[ok,t]=1;latest[ok]=t
   T,owners=self.T[t-1]
   status=tqflags[:,t-1].astype(bool)[:,owners]
   P=np.where(status[...,None],T[None],P)
   yield t,(C,H,P),np.stack([used,latest.copy(),status.sum((1,2))],1)
def control(seed):
 path=O/'controls';path.mkdir(exist_ok=True)
 data=ROOT/'cell/radio.npz'
 if (path/f'{seed}.json').exists():
  assert json.loads((path/f'{seed}.json').read_text())['sha']==pdigest(path/f'{seed}.npz')
  return
 start=time.perf_counter()
 z=b.load(data);bank=taskbank(seed)
 ctrl=Down(bank,TASK=='massive' and seed==62001)
 out=[];mode=[]
 for tsc,row in enumerate(z['mask']):
  metrics=[];m=[]
  for t,points,stat in ctrl.stream(row[1],row[2]):
   metrics.append([wb(x-bank.C[t],bank.weight) for x in points])
   m.append(stat)
  out.append(metrics);mode.append(m)
 out=np.asarray(out)
 assert out.shape==(18,24,3,24) and np.isfinite(out).all()
 dest=path/f'{seed}.npz'
 writer(dest,loss=out,status=mode,cost=z['sizes'][[1,1,2]].sum(1),methods=LINKS,ref=[reference(t) for t in range(1,25)],maps=z['opportunities'])
 dump(path/f'{seed}.json',dict(task=TASK,seed=seed,sha=pdigest(dest),radio=pdigest(data),wire=ctrl.transcript.hexdigest(),dt=time.perf_counter()-start))
 print('CONTROL',TASK,seed,round(time.perf_counter()-start,2),out.mean((0,1,3)),flush=True)
if __name__=='__main__':
 for s in sys.argv[1:]:control(int(s))
