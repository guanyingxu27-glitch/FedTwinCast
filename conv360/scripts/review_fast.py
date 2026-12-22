"""Arithmetic-only accelerator for the exact feedback indexing routine.
No new observable or client association. Rebuild the same packed masks by doubling,
perform shifts and additions with mpz, and convert the requested coefficient back to int.
Each charge, emitted index, reconstruction and timing pair is checked in the same process.
"""
from review_sync import *
import gmpy2 as gp
from gmpy2 import mpz
import gc
Original=f.Packed
class PackedFast(Original):
 def __init__(self,total,U,Z,D):
  self.U,self.Z,self.D=U,Z,D
  self.B=B=int(total)+1
  self.bmask=(mpz(1)<<B)-1
  self.y=B*(U+1);self.z=self.y*(Z+1);self.end=self.z*(D+1)
  def retain(stride,n):
   if not n:return mpz(0)
   width=int(stride*(n+1));periods=self.end//width
   assert self.end==width*periods
   unit=(mpz(1)<<int(stride*n))-1
   v=unit
   for bit in bin(periods)[3:]:
    v=(v<<width)|v;width*=2
    if bit=='1':
     v=(v<<int(stride*(n+1)))|unit;width+=int(stride*(n+1))
   assert width==self.end
   return v
  self.mx=retain(B,U);self.my=retain(self.y,Z);self.mz=retain(self.z,D)
 def take(self,F,u,z,d):
  return int(super().take(F,u,z,d))
def test():
 for total in (3,16,75,216,864):
  for u,z,d in itertools.product(range(6),range(4),range(3)):
   a=Original(total,u,z,d);b=PackedFast(total,u,z,d)
   assert all(x==y for x,y in zip((a.mx,a.my,a.mz),(b.mx,b.my,b.mz)))
 for j in range(11):
  cases=list(itertools.product(range(2),repeat=4))
  for v in cases:
   a=Original(44,v[0],v[1],v[2]);b=PackedFast(44,v[0],v[1],v[2]);assert a.times(1,j)==b.times(1,j)
def evaluate(mask,variant):
 T,n,_=mask.shape
 f.Packed=variant;f.count.cache_clear()
 first=clock()
 raw,frames,_,ws,digits,seconds=f.path_col(mask)
 end=clock()
 now=clock();el=[n]+[0]*131;gr=[];pub=[];z=0;v=1;paid=[];lim=256**(128-10*n//8)
 for j,msg in enumerate(frames[:-1]):
  tab,y,w,n2,el=f.public_decode(el,msg,j+1);gr.append((tab,y,w,n2));pub.append(w)
  v,z,b=f.advance(v,z,w,digits[j],lim);paid.append(b)
  assert len(msg)-12+len(b)<=128
 r=f.recover(pub,paid,z,lim)
 ds=[]
 for w in pub:r,t=divmod(r,w);ds.append(t)
 assert r==0 and ds==digits[:-1] and pub==ws[:-1]
 group=[0]*n;restored=[];times=[]
 # Decode every increment ONCE. Timings for the proposed numeric implementation
 # count per-frame unranking separately; prefix sums do not simulate networking.
 for tab,num in zip(gr,ds):
  c=clock();group,col=f.decode_round(group,tab,num);times.append((clock()-c)/1e6)
  restored.append(col)
 assert restored==raw[:-1]
 return (frames,ws,digits,paid,z,v),dict(total_encode_ms=(end-first)/1e6,all_decode_ms=sum(times)),np.array(seconds[:23])*1000,np.asarray(times)
def bench(family):
 from pathlib import Path
 src=R/'data/panels.npz'
 assert dig(src)=='b890b4a6ece855684fe8d45abefa9d102fb4316e827630a8fd8c7bfa97bdc2ea'
 with np.load(src)as z:m=z['mask']
 jobs=[]
 if family=='gnb':
  for n in (12,24,48,96):
   for p in range(15):
    mask=np.concatenate([m[(p+j)%15]for j in range(max(n//24,1))])
    if n==12:
     rng=np.random.default_rng(1789);mask=mask[np.sort(np.stack([rng.permutation(x)for x in np.arange(24).reshape(3,8)]).T.ravel()[:12])]
    jobs.append(('gnb',p,mask.transpose(1,0,2)))
 elif family=='iid':
  for p in range(6):
   u=np.random.default_rng(20261222+p).random((24,24,10))
   for t in (0,5,10,20,30):jobs.append((f'iid{t}',p,(u*100>=t).astype('i4')))
 else:raise ValueError(family)
 test()
 row=[]
 for index,(tag,link,mask)in enumerate(jobs):
  times={}
  for alt in ((0,1)if index%2==0 else (1,0)):
   gc.collect()
   times[alt]=evaluate(mask,[Original,PackedFast][alt])
  x,y=times[0],times[1]
  assert x[0]==y[0],(tag,link)
  raw=x[0]
  k=hashlib.sha256(b''.join(raw[0]+raw[3])+int(raw[4]).to_bytes(f.byte_width(raw[5]),'little')).hexdigest()
  for tau in range(1,24):
   row.append(dict(family=tag,n=mask.shape[1],panel=link,tau=tau,digest=k,order=index%2,orig_pack_ms=x[2][tau-1],fast_pack_ms=y[2][tau-1],
       orig_decode_ms=x[3][tau-1],fast_decode_ms=y[3][tau-1],orig_prefix_ms=sum(x[3][:tau]),fast_prefix_ms=sum(y[3][:tau]),
       orig_pack_prefix_ms=sum(x[2][:tau]),fast_pack_prefix_ms=sum(y[2][:tau]),raw_cost=10*mask.shape[1]//8))
  print('EXACT',tag,mask.shape[1],link,format(sum(x[3]),'.4f'),format(sum(y[3]),'.4f'),flush=True)
 write('fast_'+family,dict(operations=row),dict(own=dig(Path(__file__)),gmp=gp.version(),source=dig(src),
    maxRSS=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
if __name__=='__main__':
 import itertools
 os.sched_setaffinity(0,{sorted(os.sched_getaffinity(0))[-2]})
 if not (OUT/f'fast_{sys.argv[1]}.json').exists():bench(sys.argv[1])
