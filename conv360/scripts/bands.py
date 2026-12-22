"""Supplementary receiver projections in unused digits of protected packets.
Lossless regarding both gain tables. Four disjoint ranges for 1, 2, 4, 8 scalars.
Fallback range carries the *unchanged* gain-only word. No extra header bytes.
"""
import numpy as np
import dual
import local_projection as lp
from functools import lru_cache
MODE=328
LEVELS=[1,2,4,8]
@lru_cache(180)
def intervals(b):
 end=lp.fence(b)
 span=(b.cap-end)//len(LEVELS)
 return end,span
def layout(b,h):
 end,span=intervals(b)
 assert 0<=h<end<=b.cap
 u=(2*h if h<b.total else 2*(h-b.total)+1)
 for i,k in reversed(list(enumerate(LEVELS))):
  if ((u+1)<<(16*k))<=span:
   return k,end+i*span+(u<<(16*k))
 return 0,h
def unfold(b,value):
 end,span=intervals(b)
 if not 0<=value<b.cap:raise ValueError('bad extension')
 if value<end:return value,()
 if not span:raise ValueError('invalid range')
 i,z=divmod(value-end,span)
 if i>=len(LEVELS):raise ValueError('bad tag index')
 k=LEVELS[i];u=z>>(16*k)
 h=(u//2)+(u&1)*b.total
 if not 0<=h<end:raise ValueError('gain range')
 v=tuple((z>>(16*j))&65535 for j in range(k))
 if layout(b,h)!=(k,value-(z% (1<<(16*k)))):raise ValueError('noncanonical code')
 return h,v
def pack(p,t,j,table,ask):
 b=lp.header(p,t,j,lp.DUAL)
 data=bytearray(p[12:28])
 for i in range(28,len(p),192):
  row=p[i:i+192];r=row[0]
  h,d=divmod(int.from_bytes(row[41:],'little'),b.unit*b.v)
  n,base=layout(b,h)
  if ask is not None:
   if r in ask:raise ValueError('duplicate record')
   ask[r]=n
   continue
  v=table[r]
  assert len(v)==n and all(0<=int(a)<65536 for a in v)
  code=base+sum(int(a)<<(16*l) for l,a in enumerate(v))
  word=code*b.v*b.unit+d
  data.extend(row[:41]+word.to_bytes(151,'little'))
 if ask is not None:return
 out=lp.wrap(lp.HEAD.pack(1,t,MODE,j,10),data)
 assert len(out)==len(p)
 return out
def decode(p,t,j):
 b=lp.header(p,t,j,MODE)
 out={};data=bytearray(p[12:28])
 for i in range(28,len(p),192):
  row=p[i:i+192];r=row[0]
  a,d=divmod(int.from_bytes(row[41:],'little'),b.unit*b.v)
  h,v=unfold(b,a)
  if r in out:raise ValueError('duplicate record')
  out[r]=v
  data.extend(row[:41]+(h*b.unit*b.v+d).to_bytes(151,'little'))
 plain=lp.wrap(lp.HEAD.pack(1,t,lp.DUAL,j,10),data)
 return plain,out
def receive(frames,t):
 old=[];work=[];scalars={}
 for j,p in enumerate(frames,1):
  if p is None:
   old.append(None);work.append(None);continue
  x,v=decode(p,t,j)
  if v.keys()&scalars.keys():raise ValueError('duplicate record')
  _,a,b=dual.unpack(x,t,j)
  old.append(a);work.append(b);scalars.update(v)
 return old,work,scalars
def expanded(groups,sizes):
 # Partition the dequantized row vector into disjoint column ranges.
 # One inner product is sufficient for each non-overlapping component.
 spec=[];index={};out=0
 for g,ix,seq,q,m in groups:
  ns=np.array([sizes[r] for r in ix],'i4')
  assert set(ns)<=set([0,*LEVELS])
  if ns.sum()==0:
   for r in ix:index[r]=()
   continue
  col=np.repeat(np.arange(len(ix)),ns)
  begin=np.cumsum(ns)-ns
  which=np.arange(len(col))-begin[col]
  data=m[col].copy()
  # A value outside its own band is zeroed, not transmitted.
  data[(np.arange(256)[None,:]*ns[col,None]//256)!=which[:,None]]=0.
  for r,n,start in zip(ix,ns,begin):index[r]=tuple(range(out+int(start),out+int(start+n)))
  ids=np.arange(out,out+len(col))
  spec.append((g,ids,seq[col],np.ascontiguousarray(q[:,col]),data))
  out+=len(col)
 return spec,index
def write(frames,t,C,groups):
 ns={}
 for j,p in enumerate(frames,1):pack(p,t,j,None,ns)
 assert len(ns)==41
 spec,keys=expanded(groups,ns)
 codes,exact=lp.make_codes(spec,C)
 tab={r:tuple(codes[i] for i in ids) for r,ids in keys.items()}
 if codes:
  ix=list(codes)
  low,high=lp.bounds([codes[i] for i in ix])
  true=np.array([exact[i] for i in ix])
  assert np.all((true>=low)&(true<=high))
 data=[pack(p,t,j,tab,None) for j,p in enumerate(frames,1)]
 assert sum(len(p)+28 for p in data)==8432
 for j,p in enumerate(data,1):
  assert decode(p,t,j)[0]==frames[j-1]
 return data
def replay(frames,t):
 # No target, gains outside the packet, server side history or other users.
 old,work,v=receive(frames,t)
 spec,key=expanded(lp.grouped(old,t),{r:len(a) for r,a in v.items()})
 tab={k:a for r,ix in key.items() for k,a in zip(ix,v[r])}
 assert len(tab)==sum(map(len,v.values()))
 stats=np.bincount([len(y) for y in v.values()],minlength=9)
 return old,work,spec,tab,stats
def verify():
 n=0;dist=[]
 for s in range(1,13):
  for zero in range(2):
   if s==12 and not zero:continue
   b=dual.book(s,zero)
   end,span=intervals(b)
   for h in sorted({0,1,b.total//2,b.total-1,b.total,end-1,*[min(end-1,max(0,span>>(16*i+1))) for i in LEVELS]}):
    k,u=layout(b,h)
    for m in (0,1<<(16*k-1) if k else 0,(1<<(16*k))-1):
     q,tags=unfold(b,u+m)
     assert q==h and len(tags)==k and sum(z<<(16*j)for j,z in enumerate(tags))==m
     assert ((u+m+1)*b.v*b.unit)<=(1<<1208)
     n+=1
   dist.append((s,zero,layout(b,0)[0]))
 print('WIRE_CAP_OK',n,dist)
if __name__=='__main__':verify()
