
# ----- R190/mask_guard.py -----
from dataclasses import dataclass,replace
from functools import lru_cache
import numpy as np
@lru_cache(None)
def bits(H):
    assert 1<=H<=12
    mat=((np.arange(1<<H)[:,None]>>np.arange(H))&1).astype('f8')
    mat.flags.writeable=False
    return mat
@lru_cache(None)
def parts(H,code):
    idx=np.flatnonzero(bits(H)[code])
    out=bits(H)[np.sum(bits(len(idx)).astype(int)<<idx,axis=1)] if len(idx) else bits(H)[:1]
    out.flags.writeable=False
    return out
def pick_pair(M,Y,X2,MX,YX,zero):
    """Find a global optimum for one row's orthogonal proxy over both bytes.
    row residual is y-l*m-(1-d)*x. M, Y, X2, MX, YX are m.m, y.m, E||x||^2,
    m.Ex, y.Ex. Ties use the smaller first byte, then nearest-even.
    """
    grid=np.arange(256,dtype='f8')/127.
    m,y,x,b,k=[np.asarray(w)[...,None] for w in (M,Y,X2,MX,YX)]
    n=k-b*grid
    h=np.divide(n,x,out=np.zeros_like(n),where=x>0).clip(0.,1.)
    h=np.rint(255*h)/255.
    h=np.where(zero[...,None],1.,h)
    gain=grid*(2*y-grid*m)+h*(2*n-x*h)
    i=gain.argmax(-1)
    return grid[i],np.rint(255*(1-np.take_along_axis(h,i[...,None],axis=-1)[...,0]))/255.
def dot(a,b):return np.einsum('...ij,...ij->...i',a,b)
@dataclass
class Projected:
    e:np.ndarray
    x:np.ndarray
    spread:np.ndarray
    label:np.ndarray
    weight:np.ndarray
    center:np.ndarray
    ids:list
def project(anchor,C,mu,cov,labels,mass):
    """Only the 41x256 means and the within-block projected covariance are needed.
    mu is the mean of C-X; X includes the velocity prediction.
    cov can be None for exact, labeled, already delivered caches.
    """
    n=len(labels);K=len(anchor.g)
    e=np.zeros((n,K,C.shape[-1]))
    spread=np.zeros((n,K,K))
    y=np.zeros((K,C.shape[-1]))
    ids=[]
    for g in np.unique(anchor.g):
        r=np.flatnonzero(anchor.g==g)
        q=anchor.Q[g][:,anchor.i[r]]
        y[r]=q.T@C[g];e[:,r]=q.T@mu[:,g,:32]
        if cov is not None:
            v=q.T@cov[:,g,:32,:32]@q
            spread[:,r[:,None],r[None,:]]=v
        ids.append((g,r,q.T@q))
    assert np.all(mass>0)
    return Projected(e,y-e,spread,np.asarray(labels,dtype=int),mass,y,ids)
def labels_of(p):
    active,inv=np.unique(p.label,return_inverse=True)
    val=np.bincount(inv,weights=p.weight)
    mat=(active[:,None]==p.label)*p.weight[None]/val[:,None]
    return active,inv,mat
def propose(anchor,p):
    """One pooled pair per deployed receiver label and row."""
    active,inv,mat=labels_of(p)
    y=p.center
    m=anchor.m[anchor.g,anchor.i]
    x2=dot(p.x,p.x)+np.diagonal(p.spread,axis1=-2,axis2=-1)
    L,D=pick_pair(dot(m,m),dot(y,m),np.maximum(mat@x2,0.),
                  mat@dot(m,p.x),mat@dot(y,p.x),active[:,None]==0)
    return L,D
@dataclass
class Gains:
    a:np.ndarray
    b:np.ndarray
    c:np.ndarray
    def average(self,W):return Gains(*(np.einsum('uv,v...->u...',W,m) for m in (self.a,self.b,self.c)))
    def rows(self,k):return Gains(self.a[k],self.b[k],self.c[k])
    def gain(self,z,S):
        x=z*S
        return (x*self.a).sum(-1)+((x[...,None,:]@self.b)[...,0,:]*z).sum(-1)+((x[...,None,:]@self.c)[...,0,:]*x).sum(-1)
    def utility(self):
        # Expected gain for uniformly distributed receipt masks, for every choice S.
        diag=np.diagonal(self.b+self.c,axis1=-2,axis2=-1)
        U=bits(self.a.shape[-1])
        v=.5*self.a+.25*(diag+self.b.sum(-1))
        return (v@U.T)+.25*np.sum((U@self.c)*U,axis=-1)
    def separate(self,code):
        # For each possible nonempty changed subset x received, minimize over
        # unchanged packets by independent signs. Return one concrete witness.
        H=self.a.shape[-1];S=bits(H)[code]
        if code==0:return 0.,np.zeros(H),np.zeros(H)
        X=parts(H,int(code))[1:]
        B=X@self.b
        Y=(B<0)*(1-S)
        F=((self.a[:,None]+B+X@self.c)*X+B*Y).sum(-1)
        k,i=np.unravel_index(F.argmin(),F.shape)
        return float(F[k,i]),X[i],X[i]+Y[k,i]
def contributions(anchor,p,weight,pair,H=10):
    """Compute all terms. Do not neglect interactions among rows in one packet."""
    m=anchor.m[anchor.g,anchor.i]
    ix=(p.label[:,None],anchor.g,anchor.i)
    l=anchor.lam[ix];d=anchor.delta[ix]
    _,inv,_=labels_of(p)
    L,D=pair
    dl=L[inv]-l;dd=D[inv]-d
    R=l[...,None]*m-d[...,None]*p.x
    T=dl[...,None]*m-dd[...,None]*p.x
    atom=2*(dot(p.e,T)+dd*np.diagonal(p.spread,axis1=-2,axis2=-1))
    A=np.zeros((len(p.label),H));B=np.zeros((len(p.label),H,H));C=B.copy()
    for g,j,gram in p.ids:
        D1=dd[:,j];D0=d[:,j]
        V=p.spread[:,j[:,None],j[None,:]]
        Q=T[:,j]
        mix=Q@R[:,j].swapaxes(1,2)+V*(D1[:,:,None]*D0[:,None,:])
        sq=Q@Q.swapaxes(1,2)+V*(D1[:,:,None]*D1[:,None,:])
        P=(anchor.start[j,None]-1==np.arange(H)).astype('f8')
        A+=weight[g]*(atom[:,j]@P)
        B-=2*weight[g]*(P.T@(mix*gram)@P)
        C-=weight[g]*(P.T@(sq*gram)@P)
    return Gains(A,B,C)
