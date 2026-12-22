
# ----- R190/dual_gain.py -----
from functools import lru_cache
from bisect import bisect_right
from math import prod
import struct,zlib
import numpy as np
from baseline import HEAD,INFO,VER
DUAL=322
MAGIC=0xd000
LIMIT=1<<1208
@lru_cache(32)
def indices(n):
    f=((np.arange(1<<n,dtype='i4')[:,None]>>np.arange(n))&1).astype('i4')
    f.flags.writeable=False
    return f
class Book:
    def __init__(self,n,zero,y):
        assert y in (15,16) and 1<=n<=11+zero
        self.y=y
        self.mod=[256 if i==0 and zero else 65536 for i in range(n)]
        self.bytes=2*n-int(zero)
        self.pos=np.repeat(np.arange(n),[1 if v==256 else 2 for v in self.mod])
        self.mask=indices(n)
        self.v=y**256
        self.unit=1<<(8*self.bytes)
        self.cap=LIMIT//(self.v*self.unit)
        self.offset={};self.names=[];self.reverse=[]
        total=0
        for width in range(n+1):
            part=[i for i in range(1<<n) if i.bit_count()==width]
            mass=[prod(q-1 for k,q in enumerate(self.mod) if (i>>k)&1) for i in part]
            if total+sum(mass)>self.cap:break
            for i,d in zip(part,mass):
                self.offset[i]=total
                self.names.append(i);self.reverse.append(total)
                total+=d
            self.radius=width
        self.total=total
        self.rice=max(0,(self.cap-total).bit_length()-1)
        self.byte_index=[(0,0)] if zero else []
        self.byte_index.extend((k,k+1) for k in range(int(zero),self.bytes,2))
        assert total<=self.cap and (y==16 or self.radius>=1)
    def costs(self,old,new):
        # Every edit belongs to a whole previous-label decision. Distances
        # count pairs. A secondary prefix code charges byte differences.
        d=new.astype('i4')-old
        d=(d+128)%256-128
        z=2*abs(d)-(d<0)
        converted=np.eye(len(self.mod),dtype='i4')[self.pos]
        change=((d!=0).astype('i4')@converted)>0
        costs=np.stack([(z>>p)@converted for p in range(8)])
        header=4+self.bytes*(np.arange(8,dtype='i4')+1)
        return change.astype('i4'),costs,header
    def feasible(self,old,new,rice=True):
        change,cost,base=self.costs(old,new)
        use=self.mask.T
        valid=(change@use)<=self.radius
        if rice and self.rice>=min(base):
            for j,v in enumerate(base):
                if v>self.rice:break
                uncertain=np.flatnonzero(~valid.all(1))
                if not len(uncertain):break
                valid[uncertain]|=(cost[j,uncertain]@use+v<=self.rice)
        return valid.all(0)
    def digits(self,s):
        return [s[i] if i==j else s[i]+256*s[j] for i,j in self.byte_index]
    def encode(self,old,new):
        assert len(old)==len(new)==self.bytes
        u=self.digits(old);v=self.digits(new)
        tag=sum((a!=b)<<i for i,(a,b) in enumerate(zip(u,v)))
        if tag in self.offset:
            val=0
            for m,a,b in zip(self.mod,u,v):
                if a!=b:val=val*(m-1)+b-int(b>a)
            return self.offset[tag]+val
        zz=[]
        for a,b in zip(old,new):
            k=(b-a+128)%256-128
            zz.append(2*abs(k)-int(k<0))
        size,p=min((4+(p+1)*self.bytes+sum(z>>p for z in zz),p) for p in range(8))
        if size>self.rice:raise ValueError('no capacity for this amendment')
        word=p;length=3
        for k in zz:
            length+=k>>p
            word|=(1+2*(k%2**p))<<length
            length+=p+1
        word|=1<<length
        assert size==length+1 and self.total+word<self.cap
        return self.total+word
    def decode(self,old,no):
        if no<0 or no>=self.cap:raise ValueError('invalid enumeration index')
        if no<self.total:
            i=bisect_right(self.reverse,no)-1
            t=self.names[i];no-=self.reverse[i]
            u=self.digits(old)
            for j in reversed(range(len(u))):
                if (t>>j)&1:
                    no,b=divmod(no,self.mod[j]-1);u[j]=b+int(b>=u[j])
            if no:raise ValueError('leftover changes')
            return b''.join(x.to_bytes(1 if m==256 else 2,'little') for m,x in zip(self.mod,u))
        val=no-self.total
        if val==0 or val.bit_length()>self.rice:raise ValueError('invalid residual')
        p=val&7;val>>=3;out=bytearray()
        for a in old:
            if not val:raise ValueError('truncated residual')
            k=(val&-val).bit_length()-1;val>>=k+1
            z=(k<<p)+(val&((1<<p)-1));val>>=p
            if z>255:raise ValueError('bad delta')
            diff=z//2 if not z%2 else -(z//2+1)
            out.append((a+diff)%256)
        if val!=1 or self.encode(old,out)!=no:raise ValueError('bad terminator or alternate spelling')
        return bytes(out)
@lru_cache(64)
def book(n,zero,y=15):return Book(n,zero,y)
def positions(active):
    return tuple(i for s in active for i in ([1] if s==0 else [1+s,12+s]))
def fields(a,b,active):
    off=np.asarray(positions(active))
    old=np.frombuffer(b''.join(v[28:] for v in a),'u1').reshape(-1,192)
    new=np.frombuffer(b''.join(v[28:] for v in b),'u1').reshape(-1,192)
    np.testing.assert_array_equal(old[:,0],new[:,0])
    np.testing.assert_array_equal(old[:,24:],new[:,24:])
    return old[:,off],new[:,off]
def choose(active,old,new,score,y=15,rice=True):
    a=book(len(active),int(0 in active),y)
    valid=a.feasible(old,new,rice)
    assert valid[0] and (valid[a.mask.sum(1)<=a.radius]).all()
    # Choose the larger subset index on exact ties, independent of outcomes.
    value=a.mask@score
    i=len(valid)-1-int(np.where(valid,value,-np.inf)[::-1].argmax())
    assert value[i]+1.e-8>=a.radius/len(active)*sum(score)
    return a.mask[i].astype(bool)
def to15(v):
    u=0
    for b in v[::-1]:
        lo=b&15;hi=b>>4
        if lo==15 or hi==15:raise ValueError('illegal symbol')
        u=u*225+lo+15*hi
    return u
def from15(u):
    out=bytearray()
    for _ in range(128):
        u,b=divmod(u,225);hi,lo=divmod(b,15)
        out.append(16*hi+lo)
    if u:raise ValueError('bad vector')
    return bytes(out)
def wrap(h,x):return h+struct.pack('<I',zlib.crc32(h+x))+x
def parse(b,t,j,code):
    if len(b)<28 or zlib.crc32(b[:8]+b[12:])!=int.from_bytes(b[8:12],'little'):raise ValueError('CRC')
    e,k,v,h,n=HEAD.unpack_from(b)
    if (e,k,v,h,n)!=(1,t,code,j,10):raise ValueError('incorrect packet label')
    a,m,d,r,g,z=INFO.unpack_from(b,12)
    if (a,m,d,g,z&65535)!=(71,13,.75,8,16386) or not 1<=r<=6 or len(b)!=28+r*192:raise ValueError('mismatched control')
    return r,z
def dual(a,b,active,on,t):
    assert sorted(set(active))==list(active) and min(active)>=0 and max(active)<12
    assert len(a)==len(b)==10 and len(active)==len(on)
    book_=book(len(active),int(0 in active));ix=positions(active)
    sel=set(positions([s for s,v in zip(active,on) if v]))
    U=MAGIC+sum(1<<s for s in active)
    output=[]
    for j,(p,q) in enumerate(zip(a,b),1):
        r,z=parse(p,t,j,VER)
        assert parse(q,t,j,VER)==(r,z) and z<65536
        data=bytearray(p[12:26])+int(U).to_bytes(2,'little')
        for i in range(28,len(p),192):
            u=p[i:i+192];v=q[i:i+192]
            if u[0]!=v[0] or u[24:]!=v[24:]:raise ValueError('row mismatch')
            x=bytes(u[k] for k in ix);y=bytes(v[k] if k in sel else u[k] for k in ix)
            h=book_.encode(x,y)
            word=(h*book_.unit+int.from_bytes(x,'little'))*book_.v+to15(u[64:])
            data.append(u[0]);data.extend(u[24:64]);data.extend(word.to_bytes(151,'little'))
        out=wrap(HEAD.pack(1,t,DUAL,j,10),data)
        assert len(out)==len(p)
        output.append(out)
    return output
def unpack(f,t,j):
    r,k=parse(f,t,j,DUAL);U=k>>16
    if U>>12!=13 or not U&4095:raise ValueError('active groups')
    active=tuple(i for i in range(12) if (U>>i)&1)
    b=book(len(active),int(0 in active));ix=positions(active)
    x=bytearray(f[12:26])+b'\0\0';y=x.copy()
    for i in range(28,len(f),192):
        q=f[i:i+192]
        w,v=divmod(int.from_bytes(q[41:],'little'),b.v)
        h,old=divmod(w,b.unit);old=old.to_bytes(b.bytes,'little')
        work=b.decode(old,h)
        row=bytearray(192);row[0]=q[0]
        row[24:64]=q[1:41];row[64:]=from15(v)
        for k,val in zip(ix,old):row[k]=val
        x.extend(row)
        for k,val in zip(ix,work):row[k]=val
        y.extend(row)
    h=HEAD.pack(1,t,VER,j,10)
    return active,wrap(h,x),wrap(h,y)
def roundtrip(a,b,active,on,t,channel=None):
    wire=dual(a,b,active,on,t)
    if channel:wire=channel(wire)
    got=[unpack(w,t,j) for j,w in enumerate(wire,1)]
    assert all(row[0]==tuple(active) for row in got)
    old=[v[1] for v in got];new=[v[2] for v in got]
    aa,bb=fields(a,b,active);xx,yy=fields(old,new,active)
    np.testing.assert_array_equal(aa,xx)
    Q=book(len(active),int(0 in active))
    np.testing.assert_array_equal(np.where(on[Q.pos],bb,aa),yy)
    fields(a,old,active);fields(b,new,active)
    return old,new,wire
