"""A systematic GF(256) Reed-Solomon payload control with one or two parity datagrams.
RFC 5510's polynomial and systematic Vandermonde construction. The enclosing
application headers and shortening are local; this is not an RFC network endpoint.
"""
import numpy as np
import zlib,struct,functools
FULL=(1,1,3,6,6,6,6,6,6,6)
def field():
    a=1;ex=[]
    for _ in range(255):
        ex.append(a);a<<=1
        if a&256:a^=0x11d
    assert a==1 and len(set(ex))==255
    log=np.zeros(256,'i4');e=np.array(ex,'u1');log[e]=np.arange(255)
    product=e[(log[:,None]+log[None,:])%255];product[0]=0;product[:,0]=0
    return product,e,log
PRODUCT,EXP,LOG=field()
def mat(A,B):
    assert A.ndim==B.ndim==2 and A.shape[1]==B.shape[0] and len(B)>0
    return np.bitwise_xor.reduce(PRODUCT[A[:,:,None],B[None,:,:]],axis=1)
def invert(A):
    n=len(A);W=np.concatenate([A.copy(),np.eye(n,dtype='u1')],axis=1)
    for j in range(n):
        avail=np.flatnonzero(W[j:,j])
        if not len(avail):raise ValueError('matrix has deficient rank')
        i=avail[0]+j
        if i!=j:W[[i,j]]=W[[j,i]]
        W[j]=PRODUCT[W[j],EXP[(-int(LOG[W[j,j]]))%255]]
        tmp=W[:,j].copy();tmp[j]=0
        W^=PRODUCT[tmp[:,None],W[j]]
    return W[:,n:]
@functools.lru_cache(None)
def generate(K):
    assert K in (8,9)
    V=EXP[(np.arange(10)[:,None]*np.arange(K))%255]
    G=mat(V,invert(V[:K]))
    np.testing.assert_equal(G[:K],np.eye(K,dtype='u1'))
    return G
@functools.lru_cache(None)
def decoder(K,rows):return invert(generate(K)[list(rows)])
HEADER=struct.Struct('<HHHBB')
def parity(src,t,epoch=1):
    """Only bodies carry source symbols. The CRC and replicated slot header
    can be reconstructed using public epoch/geometry and are not parity data."""
    K=len(src);G=generate(K)
    out=list(src);Y=np.zeros((K,6*192),'u1')
    for i,x in enumerate(src):
        if len(x)!=28+192*FULL[i] or zlib.crc32(x[:8]+x[12:])!=struct.unpack_from('<I',x,8)[0]:
            raise ValueError('invalid source')
        Y[i,:len(x)-28]=np.frombuffer(x[28:],'u1')
    payload=mat(G[K:],Y)
    for i,v in enumerate(payload,K):
        h=HEADER.pack(epoch,t,271+K,i+1,10)
        info=struct.pack('<IIII',K,6,192,0)
        body=info+v.tobytes()
        out.append(h+struct.pack('<I',zlib.crc32(h+body))+body)
    assert sum(len(q)+28 for q in out)==9584
    return out
def usable(mask,K):
    """Availability of every record position, including extra recovery
    from shortening when fewer than K full datagrams have arrived."""
    support=np.arange(6)<np.array(FULL[:K])[:,None]
    missing=(1-mask[...,:K])@support.astype('i4')
    enough=missing<=mask[...,K:].sum(-1,keepdims=True)
    return (mask[...,:K,None].astype(bool)|enough[...,None,:])&support
def recover(blocks,K,t,epoch=1):
    """CRC or framing failure means erasure. Decode whole 192 B stripes.
    Returned source records always have their original addresses."""
    assert len(blocks)==10
    valid=np.zeros(10,'i4');y=np.zeros((10,6,192),'u1')
    for i,frame in enumerate(blocks):
        if frame is None or len(frame)!=28+192*FULL[i]:continue
        if zlib.crc32(frame[:8]+frame[12:])!=struct.unpack_from('<I',frame,8)[0]:continue
        e,seq,ver,pos,h=HEADER.unpack_from(frame)
        if (e,seq,pos)!=(epoch,t,i+1):continue
        if i>=K:
            if (ver,h)!=(271+K,10) or frame[12:28]!=struct.pack('<IIII',K,6,192,0):continue
        elif h!=K:continue
        valid[i]=1
        y[i,:FULL[i]]=np.frombuffer(frame[28:],'u1').reshape(-1,192)
    available=usable(valid,K)
    result={}
    for a,b in [(0,1),(1,3),(3,6)]:
        known=valid.copy()
        known[:K]|=(np.asarray(FULL[:K])<=a)
        ix=tuple(np.flatnonzero(known)[:K])
        if len(ix)==K:
            z=mat(decoder(K,ix),y[list(ix),a:b].reshape(K,-1)).reshape(K,b-a,192)
        else:z=y[:K,a:b]
        for j in range(a,b):
            for i in np.flatnonzero(available[:,j]):
                result[(int(i),j)]=z[i,j-a].tobytes()
    return result
def present(frames,t=1,epoch=1):
    """Validate all possible received subsets of this exact coded stream."""
    K=len(frames);ref={(i,j):f[28+192*j:28+192*(j+1)] for i,f in enumerate(frames) for j in range(FULL[i])}
    blocks=parity(frames,t,epoch)
    extra=0
    for h in range(1<<10):
        who=np.array([(h>>j)&1 for j in range(10)])
        vals=recover([x if a else None for a,x in zip(who,blocks)],K,t,epoch)
        assert all(v==ref[k] for k,v in vals.items())
        assert len(vals)==int(usable(who,K).sum())
        if sum(who)>=K:assert vals==ref
        elif len(vals)>sum(FULL[i] for i in range(K) if who[i]):extra+=1
    return extra

