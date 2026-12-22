"""A deliberately cheap receiver-side comparator to C14.
The update has no access to C, identities or other receivers' state. Fixed wire
sizes, including fall-through capacity on pre-existing C14 coded rows.
"""
from dual import book,to15,from15,parse,unpack,wrap,HEAD,DUAL,VER,np
import struct
LOCAL=325
MIXED=326
MISS=0x7fff
RADIX=15**256
assert RADIX*(1<<16)<1<<1024
def bounds(raw):
    """Conservative interval containing the server projection (or no information)."""
    u=np.asarray(raw,dtype='<u2')
    v=u.view('<f2')
    any_bad=(u!=MISS)&((~np.isfinite(v))|(abs(v)>=65504))
    if np.any(any_bad):raise ValueError('non-finite or extreme scalar')
    z=np.where(u==MISS,np.float16(0),v)
    lo=np.nextafter(z,np.float16(-np.inf)).astype('f8')
    hi=np.nextafter(z,np.float16(np.inf)).astype('f8')
    return np.where(u==MISS,-np.inf,lo),np.where(u==MISS,np.inf,hi)
def coefficients(q,m,C):
    """q is the decoded unit-vector matrix (32 by r), m the decoded r by 256.
    Guard the small scalar via a conservative binary64 dot-product envelope.
    """
    assert q.dtype==m.dtype==C.dtype==np.float64 and q.shape==(32,len(m)) and m.shape[1]==256
    assert C.shape==(32,256)
    if not np.isfinite(C).all() or np.max(abs(C))>2.**400:raise ValueError('target out of range')
    d=(m*m).sum(1)*(q*q).sum(0)
    ok=d>0
    den=np.where(ok,d,1.)
    u=((q.T@C)*m).sum(1)/den
    eps=2.**-30*(1+abs(u)+np.max(abs(C))*128/np.sqrt(den))
    ok&=(abs(u)<65504)
    raw=np.where(ok,u,0.).astype('<f2').view('<u2')
    raw[(raw&32767)>=0x7bff]=MISS
    lo,hi=bounds(raw)
    raw[(u-eps<lo)|(u+eps>hi)|~ok]=MISS
    return raw,u
def atoms(frame):
    """Extract a row at a time from an already verified C1 frame, in wire order."""
    for i in range(28,len(frame),192):
        r=frame[i:i+192]
        q=np.frombuffer(r,'i1',32,24).astype('f8')
        s=np.frombuffer(r,'<f2',4,56).astype('f8')
        v=np.frombuffer(r,'u1',128,64)
        if not q.any() or not np.isfinite(s).all() or min(s)<=0 or np.any(v>>4==15) or np.any((v&15)==15):
            raise ValueError('malformed row')
        q/=np.linalg.norm(q)
        y=np.empty(256)
        y[::2]=v>>4;y[1::2]=v&15
        yield r[0],q,(y-7)*np.repeat(s,64)
def grouped(frames,t):
    """Each input can be None. Missing packets do not contribute to any Gram entry."""
    out={};seen=set()
    for j,p in enumerate(frames,1):
        if p is None:continue
        n,control=parse(p,t,j,VER)
        if control>>16:raise ValueError('unexpected control')
        for i,q,m in atoms(p):
            if i in seen:raise ValueError('duplicate row id')
            seen.add(i);out.setdefault(i//32,[]).append((i,j-1,q,m))
    return [(g,np.array(ids),np.array(seq),np.stack(q,1),np.stack(m))
            for g,rows in out.items() for ids,seq,q,m in [zip(*rows)]]
def make_codes(groups,C):
    out={};exact={}
    for g,ix,k,q,m in groups:
        scalar,u=coefficients(q,m,C[g])
        out.update(zip(ix,map(int,scalar)));exact.update(zip(ix,u))
    return out,exact
def header(b,t,j,dual):
    _,u=parse(b,t,j,dual)
    if dual in (LOCAL,VER):
        if u>>16:raise ValueError('bad ordinary control')
        return None
    mask=(u>>16)&4095
    if u>>28!=13 or not mask:raise ValueError('bad joint control')
    return book(mask.bit_count(),mask&1)
def fence(b):
    return b.total+(1<<b.rice)
def promote(b,h,scalar):
    """Fold regular and short-rice enumeration indices. Never drop an old gain."""
    end=fence(b)
    if not 0<=h<end<=b.cap:raise ValueError('bad old word')
    z=h*2 if h<b.total else (h-b.total)*2+1
    if scalar==MISS or end+((z+1)<<16)>b.cap:return h
    return end+(z<<16)+scalar
def demote(b,key):
    end=fence(b)
    if not 0<=key<b.cap:raise ValueError('bad combined word')
    if key<end:return key,MISS
    z,scalar=divmod(key-end,1<<16)
    h=z//2+(z&1)*b.total
    if h>=end or promote(b,h,scalar)!=key:raise ValueError('noncanonical combined word')
    return h,scalar
def embed(p,t,j,codes,hybrid=False):
    b=header(p,t,j,DUAL if hybrid else VER)
    data=bytearray(p[12:28])
    for i in range(28,len(p),192):
        row=p[i:i+192];v=int(codes[row[0]])
        if not 0<=v<65536:raise ValueError('bad scalar')
        if hybrid:
            h,lo=divmod(int.from_bytes(row[41:],'little'),b.unit*b.v)
            word=promote(b,h,v)*b.v*b.unit+lo
            data.extend(row[:41]+word.to_bytes(151,'little'))
        else:
            word=to15(row[64:])+v*RADIX
            data.extend(row[:64]+word.to_bytes(128,'little'))
    out=wrap(HEAD.pack(1,t,MIXED if hybrid else LOCAL,j,10),data)
    assert len(out)==len(p)
    return out
def extract(p,t,j,hybrid=False):
    b=header(p,t,j,MIXED if hybrid else LOCAL)
    data=bytearray(p[12:28]);codes={}
    for i in range(28,len(p),192):
        row=p[i:i+192]
        if row[0] in codes:raise ValueError('duplicate row')
        if hybrid:
            upper,lo=divmod(int.from_bytes(row[41:],'little'),b.unit*b.v)
            h,v=demote(b,upper)
            data.extend(row[:41]+(h*b.v*b.unit+lo).to_bytes(151,'little'))
        else:
            v,u=divmod(int.from_bytes(row[64:],'little'),RADIX)
            if v>=65536:raise ValueError('overflow')
            data.extend(row[:64]+from15(u))
        codes[row[0]]=v
    bounds(list(codes.values()))
    old=wrap(HEAD.pack(1,t,DUAL if hybrid else VER,j,10),data)
    return old,codes
def receive(frames,t,hybrid=False):
    """Independently decodable, no other packet needed for even a joint row."""
    codes={};old=[];work=[]
    for j,f in enumerate(frames,1):
        if f is None:
            old.append(None);work.append(None);continue
        p,z=extract(f,t,j,hybrid)
        if codes.keys()&z.keys():raise ValueError('repeated id')
        codes.update(z)
        if hybrid:_,a,b=unpack(p,t,j)
        else:a=b=p
        old.append(a);work.append(b)
    return old,work,codes
def sweep(Y,groups,codes,mask,weights,exact=False):
    """One ordered pass with updated residuals. The exact option is diagnostic only.
    Y and returned work are separate buffers. Row data are common downlink data.
    A vectorized mask merely evaluates many independent listeners in one call.
    """
    work=Y.copy();floor=np.zeros(len(Y));updates=0;offers=0
    for g,ix,k,q,m in groups:
        gram=(q.T@q)*(m@m.T);d=gram.diagonal();ok=d>0
        dot=np.einsum('nik,ik->ni',q.T@work[:,g],m)
        msg=[codes[i] for i in ix]
        if exact:lo=hi=np.array(msg)
        else:lo,hi=bounds(msg)
        allow=mask[:,k].astype(bool)&(ok&np.isfinite(lo))
        offers+=int(allow.sum())
        theta=np.zeros_like(dot)
        for i in range(len(d)):
            if not ok[i]:continue
            prev=dot[:,i]/d[i]
            step=np.where(allow[:,i],np.clip(prev,lo[i],hi[i])-prev,0.)
            theta[:,i]=step
            dot+=step[:,None]*gram[i]
            floor+=weights[g]*step**2*d[i]
        work[:,g]+=q@(theta[...,None]*m)
        updates+=int((theta!=0).sum())
    return work,floor,offers,updates

