"""R190 §4. Derived verbatim kernels: receipt_model, anonymous, conditional_masks,
trace_support, upgrade and service_width. No use of model weights here."""
import numpy as np,os,sys,time,json,hashlib,math,struct,zlib
from pathlib import Path
from collections import Counter
from functools import lru_cache
from math import prod,factorial
H=10
def patterns(h):return ((np.arange(1<<h)[:,None]>>np.arange(h))&1).astype('i4')
def index(m):return np.max(m*np.arange(1,H+1),axis=-1)
def key(mask):
    j=int(index(mask))
    backward=mask[:j][::-1]
    n10=int(np.sum((backward[:-1]==1)&(backward[1:]==0)))
    n01=int(np.sum((backward[:-1]==0)&(backward[1:]==1)))
    n00=int(np.sum((backward[:-1]==0)&(backward[1:]==0)))
    return j,n10,n01,n00
def alphabet():
    allkeys=[key(x) for x in patterns(H)]
    labels=sorted(set(allkeys))
    assert len(labels)==1+H+H*(H+1)*(H-1)//6==176
    code={k:i for i,k in enumerate(labels)}
    return np.asarray([code[k] for k in allkeys],'u1'),np.array(labels,'i4')
CODE,LABEL=alphabet()
TP=struct.Struct('<HHHBB')
VERSION=201
def compositions(n,b):return math.comb(int(n)+b-1,b-1)
def rank(row):
    # colex order on b-1 stars-and-bars separators
    x=0;v=0
    for i,c in enumerate(row[:-1]):
        x+=int(c);v+=math.comb(x+i,i+1)
    return v
def unrank(n,b,v):
    assert 0<=v<compositions(n,b)
    x=int(n)+b-1
    marks=[0]*(b-1)
    for i in range(b-1,0,-1):
        lo,hi=i-1,x
        while hi-lo>1:
            mid=(lo+hi)//2
            if math.comb(mid,i)<=v:lo=mid
            else:hi=mid
        x=lo;marks[i-1]=x;v-=math.comb(x,i)
    assert v==0
    return np.diff([-1]+marks+[int(n)+b-1])-1
def shape(prev,H):
    opts=[compositions(n,H+1) for n in prev]
    total=math.prod(opts)
    return opts,total,((total-1).bit_length()+7)//8
def encode_table(J,epoch,t):
    assert J.ndim==2 and np.issubdtype(J.dtype,np.integer) and J.min()>=0
    S,r=J.shape;options,N,b=shape(J.sum(1),r-1)
    v=0
    for row,opt in zip(J,options):
        i=rank(row);assert 0<=i<opt
        v=v*opt+i
    hdr=TP.pack(epoch,t,VERSION,S,r)
    data=hdr+v.to_bytes(b,'little')
    return data+struct.pack('<I',zlib.crc32(data))
def decode_table(data,epoch,t,prev,H):
    fail=ValueError('corrupt report or inconsistent round/row totals')
    if len(data)<12 or TP.unpack_from(data)!=(epoch,t,VERSION,len(prev),H+1):raise fail
    if struct.unpack_from('<I',data,len(data)-4)[0]!=zlib.crc32(data[:-4]):raise fail
    opts,N,b=shape(prev,H)
    v=int.from_bytes(data[8:-4],'little')
    if len(data)!=12+b or v>=N:raise fail
    rows=[]
    for n,m in reversed(list(zip(prev,opts))):
        v,r=divmod(v,m)
        rows.append(unrank(int(n),H+1,r))
    return np.stack(rows[::-1])
class Packed:
    """Nonnegative coefficient table truncated at powers (N01,N00,N10-N01).
    Each monomial is allocated B bits. Total mass <= 2**(B-1) at every stage.
    No FFT rounding and no integer overflow, including rare reports.
    """
    def __init__(self,total,U,Z,D):
        self.U,self.Z,self.D=U,Z,D
        self.B=B=int(total)+1
        self.bmask=(1<<B)-1
        self.y=B*(U+1)
        self.z=self.y*(Z+1)
        self.end=self.z*(D+1)
        # Drop the boundary slice before a shift so it cannot wrap to a
        # neighbouring exponent. Each mask is a repeated run of low ones.
        ones=(1<<self.end)-1
        def retain(stride,n):
            if n==0:return 0
            period=stride*(n+1)
            if period==self.end:return (1<<(stride*n))-1
            return (ones//((1<<period)-1))*((1<<(stride*n))-1)
        self.mx=retain(B,U)
        self.my=retain(self.y,Z)
        self.mz=retain(self.z,D)
    def times(self,F,length):
        # Start in success. A run of losses increments N01 on return to
        # success, or N10-N01 when the (reversed) path finishes in loss.
        good,bad=F,0
        for _ in range(length):
            good,bad=good+((bad&self.mx)<<self.B),good+((bad&self.my)<<self.y)
        return good+((bad&self.mz)<<self.z)
    def take(self,F,u,z,d):
        if min(u,z,d)<0 or u>self.U or z>self.Z or d>self.D:return 0
        return (F>>(u*self.B+z*self.y+d*self.z))&self.bmask

LOST=[0]+[11]*11
NUM=tuple(map(int,np.bincount(CODE)))
J=tuple(map(int,LABEL[:,0]))
MEMBERS=tuple(tuple(map(int,np.flatnonzero(CODE==i))) for i in range(len(NUM)))
def target(mode,r,j):
    if mode=='preceding':
        s,k=divmod(r,11)
        return (k or LOST[s])*11+j
    assert mode=='coarse'
    return j or LOST[r]

def arrangements(h,y):
    # Complement size after deleting k fixed occurrences. Zero is allowed.
    a,b,c,d=y
    if min(*y,a-b)<0 or a-b>sum(h[2:]) or sum(y)!=sum(n*(i-1) for i,n in enumerate(h) if i>1):return 0
    if a+b+c==0:return 1
    dp=Packed(sum(y),b,c,a-b)
    F=1
    for j in range(2,H+1):
        for _ in range(h[j]):F=dp.times(F,j-1)
    return dp.take(F,b,c,a-b)
CLASSES=[tuple(i for i,j in enumerate(J) if j==k) for k in range(H+1)]
EXP=tuple((int(b),int(c),int(a-b)) for j,a,b,c in LABEL)
GROUPED={'coarse','preceding'}
def multi(n):
    return factorial(sum(n))//prod(factorial(v) for v in n)
def byrow(table):
    rows={}
    for (r,j),v in table.items():
        rows.setdefault(r,[0]*(H+1))[j]=v
    return rows
def divide(choices,actual,offset):
    """Enumerative step over a sequence of equal-weight children.
    Encoder supplies actual and accumulates preceding masses in offset.
    Decoder supplies None and an offset within the current node.
    """
    for key,size in choices:
        if size<=0:continue
        if actual is None:
            if offset<size:return key,size,offset
            offset-=size
        else:
            if actual==key:return key,size,offset
            offset+=size
    raise ValueError('unknown child or rank')
def columns(group,table,actual=None,rank=0):
    rows=byrow(table)
    if Counter(group)!={r:sum(x) for r,x in rows.items()}:raise ValueError('group sizes')
    size=prod(multi(x) for x in rows.values())
    if not 0<=rank<size:raise ValueError('J rank')
    vector=[]
    for k,r in enumerate(group):
        x=rows[r];n=sum(x)
        it=((j,size*v//n) for j,v in enumerate(x) if v)
        j,size,rank=divide(it,None if actual is None else actual[k],rank)
        vector.append(j);x[j]-=1
    assert size==1 and (actual is not None or rank==0)
    return tuple(vector),rank
@lru_cache(4096)
def count(h,y):
    z=arrangements(h,y)
    if z<=0:raise ValueError('empty totals')
    return z
def fillings(js,y,actual=None,rank=0):
    a,b,c,_=y;remaining=b,c,a-b
    dp=Packed(sum(y),*remaining)
    suffix=[1]*(len(js)+1)
    for i in reversed(range(len(js))):
        suffix[i]=dp.times(suffix[i+1],max(0,js[i]-1))
    h=tuple(js.count(j) for j in range(H+1))
    size=dp.take(suffix[0],*remaining)
    if size!=count(h,y) or not 0<=rank<size:raise ValueError('mask rank')
    masks=[]
    for k,j in enumerate(js):
        u,v,d=remaining
        def choices():
            for idx in CLASSES[j]:
                r,s,e=EXP[idx]
                mult=dp.take(suffix[k+1],u-r,v-s,d-e)
                yield idx,NUM[idx]*mult
        idx,block,rank=divide(choices(),None if actual is None else int(CODE[actual[k]]),rank)
        each=block//NUM[idx]
        if actual is None:
            w,rank=divmod(rank,each)
            masks.append(MEMBERS[idx][w])
        else:
            rank+=MEMBERS[idx].index(actual[k])*each
            masks.append(actual[k])
        remaining=tuple(x-y0 for x,y0 in zip(remaining,EXP[idx]))
    assert remaining==(0,0,0) and (actual is not None or rank==0)
    if actual is not None and rank>=size:raise ArithmeticError('prefix sum')
    return tuple(masks),rank
def width(ways):
    if ways<1:raise ValueError('empty')
    return (ways-1).bit_length()
def radices(mode,reports):
    for tab,h,y in reports:
        if mode=='bitmap':yield 1,1
        elif mode=='type':yield 1,prod(NUM[i] for i in tab)
        else:
            g=prod(multi(x) for x in byrow(tab).values()) if mode in GROUPED else 1
            yield g,count(h,y)
def byte_width(w):
    if w < 1:
        raise ValueError('empty class')
    return ((w-1).bit_length()+7)//8


def step(q, w, cap):
    if min(q, w, cap) < 1:
        raise ValueError('empty class')
    v = q*w
    k = byte_width(ceil_div(v, cap))
    after = ceil_div(v, 256**k)
    assert after <= cap and (not k or v > cap*256**(k-1))
    return k, after


def pack_vector(digits, radix):
    i = 0
    for digit in reversed(digits):
        if not 0 <= digit < radix:
            raise ValueError('digit')
        i = i*radix+int(digit)
    return i


def unpack_vector(x, radix, n):
    digits = []
    for _ in range(n):
        x, digit = divmod(x, radix)
        digits.append(digit)
    if x:
        raise ValueError('excess bits')
    return tuple(digits)


def capacity(radix):
    return 256**PAYLOAD // (radix**N)


def ceil_div(a,b):return -(-a//b)
def advance(q, encoded, w, r, cap):
    if not (0 <= r < w and 0 <= encoded < q):
        raise ValueError('invalid old code')
    k, after = step(q, w, cap)
    high, low = divmod(w*encoded+r, 256**k)
    assert 0 <= high < after
    return after, high, low.to_bytes(k, 'little')


def recover(ws, parts, tail, cap):
    """Caller has only the public radices and transmitted low bytes."""
    if len(ws) != len(parts):
        raise ValueError('number of releases')
    q = 1
    states = []
    for w, low in zip(ws, parts):
        k, after = step(q, w, cap)
        if k != len(low):
            raise ValueError('incorrect width')
        states.append(q)
        q = after
    if not 0 <= tail < q:
        raise ValueError('tail')
    z = tail
    rank = 0
    for old, w, low in reversed(list(zip(states, ws, parts))):
        z, digit = divmod(z*256**len(low)+int.from_bytes(low, 'little'), w)
        if z >= old:
            raise ValueError('unused index')
        rank = rank*w + digit
    assert not z and rank < prod(ws)
    return rank


# A raw client message has eight bytes for fixed fields plus two for the ten bits.
# Wire uses the 41-byte accounting specified in the paper (28+7+2+4).
ROOT=Path(__file__).resolve().parent.parent
def dump(p,obj):
 tmp=p.with_suffix('.tmp')
 tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=1,allow_nan=False))
 tmp.replace(p)
def arr_digest(x):return hashlib.sha256(np.array(x,dtype='<i2').tobytes()).hexdigest()
def observation(mask,t):
 a=np.array(mask,dtype='i4')
 assert a.ndim==2 and a.shape[-1]==10 and ((a==0)|(a==1)).all()
 words=a@(1<<np.arange(10))
 out=[]
 for i,w in enumerate(words):
  b=struct.pack('<HHHBH',184,t,i,10,w)
  msg=b+struct.pack('<I',zlib.crc32(b))
  assert len(msg)+28==41 and zlib.crc32(msg[:-4])==int.from_bytes(msg[-4:],'little')
  u,v,k,h,word=struct.unpack('<HHHBH',msg[:9])
  assert (u,v,k,h)==(184,t,i,10) and word<1024
  out.append(word)
 return tuple(out)
def make(group,word,t):
 key=LABEL[CODE[np.asarray(word)]]
 js=tuple(map(int,key[:,0]))
 tab=Counter(zip(group,js))
 totals=tuple(map(int,key[:,1:].sum(0)))
 a=np.zeros((132,11),dtype='i4')
 for k,n in tab.items():a[k]=n
 raw=encode_table(a,127,t)[:-4]+bytes(totals)
 frame=raw+struct.pack('<I',zlib.crc32(raw))
 return frame,tab,js
def public_decode(previous,frame,t):
 assert zlib.crc32(frame[:-4])==int.from_bytes(frame[-4:],'little')
 raw=frame[:-7]
 tab=decode_table(raw+struct.pack('<I',zlib.crc32(raw)),127,t,previous,10)
 table=Counter({(int(x),int(y)):int(tab[x,y]) for x,y in zip(*np.nonzero(tab))})
 a,b,c=frame[-7:-4]
 h=tuple(map(int,tab.sum(0)))
 y=(a,b,c,sum(n*max(0,i-1) for i,n in enumerate(h))-a-b-c)
 nxt=[0]*132
 for (r,j),n in table.items():nxt[target('preceding',r,j)]+=n
 n1=prod(multi(u) for u in byrow(table).values());n2=count(h,y)
 return table,y,n1*n2,n2,nxt
def decode_round(group,report,digit):
 tab,y,w,n2=report
 assert 0<=digit<w
 jrank,rank=divmod(digit,n2)
 js,_=columns(group,tab,None,jrank)
 masks,_=fillings(js,y,None,rank)
 return [target('preceding',r,j) for r,j in zip(group,js)],masks
def path_col(data,order=None):
 # data is T x N x 10. Public decoding never receives raw messages or future inputs.
 T,N,_=data.shape
 prev=[N]+[0]*131
 group=[0]*N
 ws=[];digits=[];frames=[];reports=[];raw=[];ts=[]
 for t,m in enumerate(data,1):
  t0=time.perf_counter()
  col=observation(m,t);raw.append(col)
  payload,tab,js=make(group,col,t)
  table,y,w,n2,prev=public_decode(prev,payload,t)
  assert table==tab
  j,r=columns(group,tab,js)
  _,u=fillings(js,y,col)
  d=r*n2+u
  assert 0<=d<w
  frames.append(payload)
  reports.append((table,y,w,n2));ws.append(w);digits.append(d)
  group=[target('preceding',a,b) for a,b in zip(group,j)]
  ts.append(time.perf_counter()-t0)
 return raw,frames,reports,ws,digits,ts

def comp(raw):
 # Causal rANS. One fixed protocol field distinguishes raw and compressed,
 # compressed layout includes a mode byte, 4 bytes of final state and flush bytes.
 N=len(raw[0]);bits=N*10;L=1<<23;full=1<<12
 seq=[];encoded=[];modes=[];freq=np.zeros(bits,'i8')
 for t,col in enumerate(raw):
  w=pack_vector(col,1024);x=np.array([(w>>i)&1 for i in range(bits)])
  f=(full*(freq+1)//(t+2)).clip(1,full-1).tolist()
  fr=L;payload=bytearray()
  for i in reversed(range(bits)):
   F=f[i] if x[i] else full-f[i]
   offset=(full-f[i]) if x[i] else 0
   while fr>=((L>>12)<<8)*F:payload.append(fr&255);fr>>=8
   fr=((fr//F)<<12)+fr%F+offset
  coded=bytes([1])+fr.to_bytes(4,'little')+payload[::-1]
  plain=w.to_bytes((bits+7)//8,'little')
  if len(coded)<len(plain):
   b=coded;modes.append(1)
   st=int.from_bytes(b[1:5],'little');out=0;ptr=5
   for i in range(bits):
    a=st&(full-1);one=a>=full-f[i]
    F=f[i] if one else full-f[i];start=full-f[i] if one else 0
    st=F*(st>>12)+a-start
    while st<L:
     st=(st<<8)+b[ptr];ptr+=1
    out|=int(one)<<i
   assert st==L and ptr==len(b)
  else:
   b=plain;out=int.from_bytes(b,'little');modes.append(0)
  rec=unpack_vector(out,1024,N);assert rec==col
  seq.append(rec);encoded.append(len(b))
  freq+=np.array([(out>>i)&1 for i in range(bits)])
 return encoded,modes

def audit(data,capacities,case,write=False):
 T,N,H=data.shape
 assert T==24 and H==10 and N in [8,16,24]
 raw,frames,reports,ws,digits,time_s=path_col(data)
 plain=(10*N+7)//8
 compressed,modes=comp(raw)
 ack=[len(x)-12 for x in frames]
 raw_hash=arr_digest(raw)
 out=dict(case=case,N=N,src=raw_hash,rans=compressed,rans_mode=modes,group=ack,raw=plain,radix=list(map(str,ws)),encode_seconds=time_s,tests=[])
 # Group resolution can be done once for each prefix even when capacities differ.
 rx=[N]+[0]*131;rg=[0]*N;rr=[];rw=[];base=[];decoded=[]
 for t,fr in enumerate(frames,1):
  a,b,w,n2,rx=public_decode(rx,fr,t);rr.append((a,b,w,n2));rw.append(w)
 assert rw==ws
 for B in capacities:
  c=B-plain;limit=256**c
  parts=[];alpha=1;v=0;q=1;test=[]
  for tau in range(1,T):
   t0=time.perf_counter()
   q,v,p=advance(q,v,ws[tau-1],digits[tau-1],limit);parts.append(p);alpha*=ws[tau-1]
   b=byte_width(q);fullwidth=byte_width(alpha)
   assert b<=c and (b+sum(map(len,parts))>=fullwidth)
   paid=[len(x) for x in parts]
   deficits=[max(0,u+z-B) for u,z in zip(paid,ack)]
   packet=pack_vector(raw[tau],1024).to_bytes(plain,'little')+v.to_bytes(b,'little')
   assert len(packet)<=B
   tail=int.from_bytes(packet[plain:],'little')
   new=unpack_vector(int.from_bytes(packet[:plain],'little'),1024,N)
   rank=recover(rw[:tau],parts,tail,limit)
   ds=[]
   for w in rw[:tau]:
    rank,d=divmod(rank,w);ds.append(d)
   assert rank==0 and ds==digits[:tau]
   if B==capacities[0]:
    # Reconstruct the entire history without reading the observed client assignments.
    gr=[0]*N;reformed=[]
    for report,d in zip(rr,ds):
     gr,ms=decode_round(gr,report,d);reformed.append(ms)
    assert reformed==raw[:tau] and new==raw[tau]
    base.append(arr_digest(reformed+[new]))
    if tau==12:decoded=reformed+[new]
   # Subsequent updates are exactly the newly confirmed bitmaps.
   if B==capacities[0]:assert arr_digest(reformed+[new]+raw[tau+1:])==raw_hash
   totals=sum(ack[:tau])+sum(paid)+b+(T-tau)*plain
   alt=sum(ack[:tau])+sum(paid)+b+sum(compressed[tau:])
   prelow=max(0,fullwidth-c)
   assert sum(paid)>=prelow
   test.append(dict(tau=tau,b=paid[-1],paid=sum(paid),tail=b,zp_tail=fullwidth,zp_deficit=max([0,fullwidth-c]+[n-B for n in ack[:tau]]),deficit=max(deficits),feasible=max(deficits)==0,full_lower=prelow,overhead=sum(paid)-prelow,total_payload=totals,total_rans=alt,peak_payload=max([n+a for n,a in zip(paid,ack)]+[plain+b]),recover_s=time.perf_counter()-t0))
  out['tests'].append(dict(cap=B,fixed=T*(8432+41*N+40),raw_payload=plain*T,rar_payload=sum(compressed),values=test))
 out['recovered']=base
 if write:
  p=ROOT/'comm'
  p.mkdir(exist_ok=True)
  dump(p/(case+'.json'),out)
  dec=np.array(decoded,dtype='u2')
  assert dec.shape==(13,N)
  np.savez(p/(case+'.npz'),history=dec,group_lengths=ack,report=np.frombuffer(b''.join(frames),'u1'))
 return out

def one(job):
 p,n=job
 src=ROOT/'data/panels.npz'
 with np.load(src) as z:
  assert z['ms']==8 and z['mask'].shape==(15,24,24,10)
  mask=z['mask'][p].transpose(1,0,2)
  assert len(set(z['ids'].flat))==360
  idx=np.sort(np.random.default_rng(1789).permutation(24)[:n])
  if n!=24:
   # Each ordered block of eight is one load. Nested, fixed strata.
   strata=np.arange(24).reshape(3,8)
   rng=np.random.default_rng(1789)
   idx=np.sort(np.stack([rng.permutation(r) for r in strata]).T.ravel()[:n])
   assert np.ptp(np.bincount(idx//8))==1
  else:idx=np.arange(n)
  mask=mask[:,idx,:]
  name=f'g{p:02d}-n{n}'
  caps=[1152-41*n-40] if n!=24 else [128,96,64]
  out=audit(mask,caps,name,True)
  q=dict(panel=p,hw=str(z['hardware'][p]),case=name,clients=n,rows=idx.tolist(),cap=caps[0],passed=[sum(int(u['feasible']) for u in entry['values']) for entry in out['tests']],zp=[sum(int(u['zp_deficit']==0) for u in entry['values']) for entry in out['tests']],primary=out['tests'][0]['values'][11])
  print('PROTOCOL',name,q['passed'],q['zp'],flush=True)
  return q
def main():
 import multiprocessing as mp
 start=time.time()
 source=ROOT/'data/panels.npz'
 assert hashlib.sha256(source.read_bytes()).hexdigest()==json.loads((ROOT/'data/panels.json').read_text())['digest']
 os.makedirs(ROOT/'comm',exist_ok=True)
 out=[one((0,24))]
 if len(sys.argv)>1 and sys.argv[1]=='pilot':return
 with mp.get_context('spawn').Pool(6) as pool:
  out+=pool.map(one,[(p,n) for p in range(15) for n in (24,16,8) if (p,n)!=(0,24)])
 assert len(out)==45
 dump(ROOT/'comm/summary.json',dict(source=hashlib.sha256(source.read_bytes()).hexdigest(),elapsed=time.time()-start,obs=out))
 print('FEEDBACK COMPLETE',round(time.time()-start,3))
if __name__=='__main__':main()
