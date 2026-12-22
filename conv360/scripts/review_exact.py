"""Independent enumeration at frozen binary64 operands. Only shared wire/target/test inputs.
No import of the original encoder, candidate engine or reference scorer.
The old labels are read for scoring only after ALL checks on this input have finished.
"""
import os,sys,time,ctypes as ct,numpy as np,hashlib,json,struct,zlib,resource
from pathlib import Path
from fractions import Fraction as Fr
from types import SimpleNamespace
R=Path('/root/tmc190');S=R/'conv360/scripts';LIB=R/'conv360/aux/exact_review.so'
OUT=Path('/dev/shm/ftc-review-r1/bench')
SRC=Path('/dev/shm/ftc-verify-input')
def sha(x):return hashlib.sha256(Path(x).read_bytes()).hexdigest()
def ck(x):return json.loads(Path(x).read_text())
def tblob(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def nd(dtype):return np.ctypeslib.ndpointer(dtype=dtype,flags=('C_CONTIGUOUS','ALIGNED'))
calc=ct.CDLL(str(LIB)).enumerate_exact
F,I=nd('f8'),nd('i4')
calc.argtypes=[F,F,F,I,I,F,F,F,I,ct.c_int,I,I,I]
calc.restype=ct.c_int
def finite(u):return np.require(u,dtype='f8',requirements=['C','A'])
def whole(u):return np.require(u,dtype='i4',requirements=['C','A'])
def decide(X,T,w,g,p,q,a,theta,trial):
 c=len(trial);assert c>0 and trial.shape==(c,)
 assert X.shape==T.shape==(8,32,256) and w.shape==(8,) and g.shape==p.shape==(41,) and q.shape==(41,32)and a.shape==(41,256)and theta.shape==(2,41,2)
 bad=np.empty(c,dtype='i4');first=bad.copy();bits=np.zeros(2,dtype='i4')
 rc=calc(finite(X),finite(T),finite(w),whole(g),whole(p),finite(q),finite(a),finite(theta),whole(trial),c,bad,first,bits)
 assert rc==0 and np.all((bad>0)==(first>=1))and np.all(bad<1024)and np.all(first<1024),rc
 return bad,first,bits
def toy():
 # Cross-check exact arithmetic against direct Fraction decoding. Four active
 # packets, two sharing a block and one containing multiple records. Other six
 # packets have zero payloads, so each mask is replicated 64 times.
 for sd in range(9):
  rng=np.random.default_rng(891+sd)
  x=np.zeros((8,32,256));t=x.copy();w=rng.uniform(.3,2,8)
  g=np.arange(41)%8;p=np.arange(41)%10;q=np.zeros((41,32));a=np.zeros((41,256))
  theta=rng.random((2,41,2))
  x[:2,:3,:4]=rng.normal(size=(2,3,4));t[:2,:3,:4]=rng.normal(size=(2,3,4))
  g[:6]=[0,0,1,0,0,1];p[:6]=[0,0,0,1,2,3];q[:6,:3]=rng.normal(size=(6,3));a[:6,:4]=rng.normal(size=(6,4))
  if sd==0:theta[1]=theta[0]
  if sd==1:q[:]=0
  if sd==2:q[1]=-q[0];theta[:,1]=theta[:,0];a[1]=a[0]
  if sd==3:theta[1]=np.nextafter(theta[0],np.inf)
  if sd==4:x*=2.**-65
  if sd==5:x*=2.**55
  if sd==6:t*=0;q*=0.0001
  if sd==7:w[1]=0.
  sel=np.arange(1,16,dtype='i4');n,first,bits=decide(x,t,w,g,p,q,a,theta,sel)
  def value(mask,trial):
   E=Fr(0)
   for b in range(2):
    for k in range(4):
     y=[Fr(float(v))for v in x[b,:3,k]];u=y.copy()
     for j in range(6):
      if g[j]!=b or not (mask & 1<<p[j]):continue
      L,D=[Fr(float(v))for v in theta[int(bool(trial & 1<<p[j])),j]]
      d=[Fr(float(v))for v in q[j,:3]]
      z=L*Fr(float(a[j,k]))-D*sum(v*c for v,c in zip(d,y))
      u=[v+z*c for v,c in zip(u,d)]
     E+=Fr(float(w[b]))*sum((r-Fr(float(v)))**2 for r,v in zip(u,t[b,:3,k]))
   return E
  base=[value(m,0)for m in range(16)]
  for j,bset in enumerate(sel):
   v=[m for m,e in enumerate(base)if value(m,int(bset))>e]
   assert len(v)*64==n[j]and (v[0]if v else -1)==first[j],(sd,bset,len(v),n[j])
  print('FRACTION PASS',sd,bits,flush=True)
def unpack(c,t,counts):
 q=[];a=[];g=[];p=[];theta=[];i=0
 assert np.array_equal(counts,[28+192*j for j in (1,1,3,6,5,5,5,5,5,5)])
 for k,n in enumerate(counts):
  buf=c[i:i+n].tobytes();i+=n
  epoch,v,ver,j,u,crc=struct.unpack_from('<HHHBBI',buf)
  assert (epoch,v,ver,j,u)==(1,t,195,k+1,10)and crc==zlib.crc32(buf[:8]+buf[12:])
  for off in range(28,len(buf),192):
   r=buf[off:off+192]
   p.append(k);g.append(r[0]//32)
   d=np.array(struct.unpack_from('32b',r,24),dtype='f8');q.append(d/np.sqrt(sum(v*v for v in d)))
   gains=np.stack([np.asarray(list(r[1:13]))/127.,np.asarray([0]+list(r[13:24]))/255.],1)
   theta.append(gains)
   sc=struct.unpack_from('<4e',r,56)
   a.append([(v-7)*sc[off//32] for off,y in enumerate(r[64:])for v in (y>>4,y&15)])
 assert i==len(c) and len(q)==41
 return SimpleNamespace(p=whole(p),g=whole(g),q=finite(q),a=finite(a),theta=finite(theta).transpose(1,0,2).copy())
def forecast(M,y,h):
 x,v,r=y
 pre=x+.75*v
 change=np.zeros_like(x)
 for block in np.unique(M.g):
  ix=np.flatnonzero(M.g==block)
  proj=M.q[ix]@pre[:,block]
  row=M.theta[r][:,ix]
  vec=row[:,:,0,None]*M.a[ix]-row[:,:,1,None]*proj
  change[:,block]=M.q[ix].T@(h[:,M.p[ix],None]*vec)
 top=(h*np.arange(1,11)).max(1)
 nxt=np.where(top,top,np.where(r==0,0,11))
 return pre+change,.75*v+.25*change,nxt
def paths(x):
 v=np.zeros((24,8,32,256));state=(v,v.copy(),np.zeros(24,dtype=int))
 for t,k in enumerate(x,1):
  prev=state
  state=forecast(FRAMES[t-1],state,k)
  if t>=13:
   y=(v,v,prev[2]);one=forecast(FRAMES[t-1],y,k)
   assert np.array_equal(one[2],state[2])
   yield state[0]+.75*state[1],state[2],one[0]+.75*one[1]
def drive(name,pilot=False):
 OUT.mkdir(exist_ok=True,parents=True)
 src=SRC/(name+'.npz')
 meta=ck(src.with_suffix('.json'))
 assert sha(src)==meta['sha'] and sha(S/'review_plan.json')==meta['plan']
 output='verified_'+name[len('verify_inputs_'):]+('_trial' if pilot else '')
 f=OUT/(output+'.npz')
 if f.with_suffix('.json').exists():
  assert ck(f.with_suffix('.json'))['sha']==sha(f)
  return
 start=time.perf_counter()
 with np.load(src,allow_pickle=False)as data:
  global FRAMES
  FRAMES=[unpack(k,t,data['counts'])for t,k in enumerate(data['wire'],1)]
  # Only the identifiers are inputs: link, version, group and changed packet indices.
  key=data['truth'][:,:4].astype(int);target=data['target'];w=data['weight'];obs=data['received'];fits=data['fits']
 if pilot:key=key[(key[:,0]==0)&(key[:,1]==14)]
 H=len(key);assert len(np.unique(key,axis=0))==H
 harmed=np.full((H,24),65535,dtype='u2')
 first=np.full((H,24),65535,dtype='u2')
 variants=np.zeros((H,3),dtype='u2')
 ncall=0;nmask=0;largest=0;den=0
 for panel in np.unique(key[:,0]):
  for t,(x,r,one)in enumerate(paths(obs[panel,:,:23].transpose(1,0,2)),14):
   if pilot and t>14:break
   z=FRAMES[t-1];tar=target[t-14];tag=(key[:,0]==panel)&(key[:,1]==t)
   for grp in np.unique(key[tag,2]):
    a=np.flatnonzero(tag&(key[:,2]==grp))
    slots=np.flatnonzero(r==grp);assert len(slots)>0
    edits=fits[panel,t-14,grp].astype('f8')/np.array([127.,255.])
    theta=np.stack((z.theta[grp],edits))
    def run(v):
     nonlocal ncall,largest,den
     ncall+=1
     harm,gap,bits=decide(v,tar,w,z.g,z.p,z.q,z.a,theta,key[a,3])
     largest=max(largest,bits[0]);den=max(den,bits[1])
     return harm,gap
    for vec in (x,one):
     memo={}
     for u in slots:
      h=tblob(vec[u])
      if h not in memo:memo[h]=run(vec[u])
      b,d=memo[h]
      if vec is x:
       harmed[a,u]=b;first[a,u]=np.where(d<0,65535,d);nmask+=1024*len(a)
      else:variants[a,2]=np.maximum(variants[a,2],b)
    variants[a,0]=run(np.zeros_like(x[0]))[0]
    variants[a,1]=run(np.mean(x[slots],axis=0))[0]
  print('CHECK',name,panel,ncall,nmask,round(time.perf_counter()-start,2),flush=True)
 act=harmed!=65535;assert np.all(act.any(1))and nmask==int(act.sum())*1024
 ours=(np.where(act,harmed,0).max(1)==0)
 assert np.all(((first!=65535)==((harmed!=65535)&(harmed!=0))))
 with np.load(src,allow_pickle=False)as data:truth=data['truth']
 if pilot:truth=truth[(truth[:,0]==0)&(truth[:,1]==14)]
 assert np.array_equal(truth[:,:4],key)
 oracle=truth[:,4];method=truth[:,9]
 diff=int(sum(ours!=oracle));mismatch=int(sum(ours!=method))
 extra=dict(reference_mismatch=diff,method_mismatch=mismatch,source=meta['sha'],cpu_calls=ncall,nmask=nmask,events=H,
          width=int(largest),denominator=int(den),seconds=time.perf_counter()-start,method=sha(Path(__file__)),maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          plan=sha(S/'review_plan.json'),lib=sha(LIB),impl=sha(S/'review_exact.cc'))
 with f.with_suffix('.stage').open('wb')as h:
  np.savez_compressed(h,harmed=harmed,first=first,key=key.astype('u2'),accept=ours.astype('u1'),ablation=variants)
 f.with_suffix('.stage').replace(f)
 extra['sha']=sha(f)
 f.with_suffix('.stage').write_text(json.dumps(extra,sort_keys=True));f.with_suffix('.stage').replace(f.with_suffix('.json'))
 print('AUDIT',name,H,diff,mismatch,int(ours.sum()),(variants==0).sum(0),extra['width'],extra['denominator'],flush=True)
if __name__=='__main__':
 if sys.argv[1]=='test':toy()
 else:drive('verify_inputs_'+sys.argv[1],len(sys.argv)>2 and sys.argv[2]=='sample')
