"""Independent full-space packet increments, exhaustive paired scores and directed fallback.
All scores in this module are gains (old minus new). Article delta has opposite sign."""
from broadcast import *
from quadratic import Gains
INF=np.inf
def norm_w_sq(x,w):return wb(x,w)
def dense_coeff(rec,pred,C,w,ix,r,L,D,inv,pr):
 # Independent reference. Raw rows come from byte parsing. Form dense packet
 # increments in the actual 32x256 block space, without using reverse projections.
 n=len(ix)
 ah=np.zeros((n,10));bh=np.zeros((n,10,10));ch=np.zeros_like(bh)
 proj=np.zeros((n,41,256));eps1=np.zeros(n);eps2=np.zeros(n);resnorm=np.zeros(n);mag=np.zeros(n);trans=np.zeros(n)
 support=np.zeros((n,10),bool)
 for g,j in rec.here:
  pos=rec.pos[j];q=rec.Q[j];a=rec.A[j];groups=np.unique(pos)
  x=pred[ix,g];ref=C[g]-x
  col=q@x;proj[:,j]=col
  lam=rec.l[r][:,j,None];d=rec.d[r][:,j,None]
  alt=L[inv][:,j,None];ad=D[inv][:,j,None]
  cl=lam*a-d*col;cw=alt*a-ad*col
  errq=abs(q)@abs(x)
  U=[];W=[];ep1=abs(x)+abs(C[g]);ep2=abs(x)*2
  for p in groups:
   a0=(pos==p)
   atom=q[a0].T
   left=atom@cl[:,a0];right=atom@cw[:,a0]
   U.append(left.reshape(n,-1));W.append(right.reshape(n,-1))
   # Recordwise envelopes. Positive sums bound absolute products before cancellation.
   leftscale=abs(atom)@(abs(lam[:,a0]*a[a0])+abs(d[:,a0])*errq[:,a0])
   rightscale=abs(atom)@(abs(alt[:,a0]*a[a0])+abs(ad[:,a0])*errq[:,a0])
   ep1+=leftscale;ep2+=leftscale+rightscale
   support[:,p]|=np.any(((lam[:,a0]!=alt[:,a0])&(a[a0]!=0))|((d[:,a0]!=ad[:,a0])&(errq[:,a0]!=0)),axis=(1,2))
  u=np.stack(U,1);z=np.stack(W,1)-u
  # Weighted packet Gram of full-space direct reconstruction. The number of
  # receivers can be less than N due to exact history merging.
  idx=(slice(None),groups[:,None],groups[None,:])
  ah[:,groups]+=2*w[g]*np.einsum('npj,nj->np',z,ref.reshape(n,-1))
  bh[idx]-=2*w[g]*(z@u.swapaxes(-1,-2))
  ch[idx]-=w[g]*(z@z.swapaxes(-1,-2))
  eps1+=w[g]*np.sum(ep1*ep1,axis=(1,2))
  eps2+=w[g]*np.sum(ep2*ep2,axis=(1,2))
  # Difference between the independent center and the reverse reconstruction.
  oldrev=lam*rec.A[j]-d*pr.x[:,j]
  zrev=(alt-lam)*rec.A[j]-(ad-d)*pr.x[:,j]
  er1=np.zeros_like(x);er2=np.zeros_like(x)
  for p in groups:
   on=(pos==p)
   er1+=abs(q[on].T@(cl[:,on]-oldrev[:,on]))
   er2+=abs(q[on].T@((cw[:,on]-cl[:,on])-zrev[:,on]))
  resnorm+=w[g]*np.sum(er1*er1,axis=(1,2))
  trans+=w[g]*np.sum(er2*er2,axis=(1,2))
  mag+=w[g]*np.sum((np.sum(abs(z),axis=1))**2,axis=1)
 # Conservative over all subsets, with guard factors above count of elementary
 # operations per coordinate (32-term dot, 41 possible row increments).
 eps=np.finfo(float).eps
 e1=np.nextafter(np.sqrt(resnorm)+512*eps*np.sqrt(eps1),INF)
 e2=np.nextafter(np.sqrt(trans)+512*eps*np.sqrt(eps2),INF)
 dnorm=np.sqrt(mag)+e2
 rnorm=np.sqrt(eps1)+e1
 e3=(16384*eps)*(2*rnorm+dnorm)*dnorm
 envelope=np.nextafter((2*e1*dnorm+2*e2*(dnorm+rnorm)+e2**2+2*e1*e2+e3)*(1+4096*eps),INF)
 g=Gains(ah,bh,ch)
 return g,proj,support,envelope
def interval_scalar(ref,sel):
 # Given precomputed direct scores and code, useful for diagnostic logging only.
 return ref.gain(ALL,ALL[sel])
def narrowed(rec,forecast,C,w,rows,L,D,r,mask,choice,precision):
 """Tighten an ambiguous pair by outward-rounded MPFR full-space replay.
 Fixed double inputs (direction, code gains, pred and target) define the comparison."""
 import gmpy2 as gp
 down=gp.context(precision=precision,round=gp.RoundDown)
 up=gp.context(precision=precision,round=gp.RoundUp)
 mp=gp.mpfr
 zero=mp(0)
 desc=[]
 for g,j in rec.here:
  jj=j[ALL[mask,rec.pos[j]].astype(bool)]
  if not len(jj):continue
  mod=ALL[choice,rec.pos[jj]].astype(bool)
  if not mod.any():continue
  if not np.any((L[jj[mod]]!=rec.l[r,jj[mod]])|(D[jj[mod]]!=rec.d[r,jj[mod]])):continue
  desc.append((g,jj,mod))
 if not desc:return 0,0
 # For a record, form an outward interval for lambda*a - d*projection.
 # Squared residuals are enclosed separately before taking their difference.
 acc0=[zero,zero];acc1=[zero,zero]
 for g,jj,mod in desc:
  cells=forecast[g];tar=C[g];wg=mp(float(w[g]))
  qs=[[mp(float(x)) for x in rec.Q[j]] for j in jj]
  for k in range(256):
   vals=[mp(float(v)) for v in cells[:,k]]
   lc=[];hc=[]
   for a,j in enumerate(jj):
    yl=zero;yu=zero
    for u,v in zip(qs[a],vals):
     yl=down.add(yl,down.mul(u,v));yu=up.add(yu,up.mul(u,v))
    v=mp(float(rec.A[j,k]))
    for idx in [0,1]:
     changed=idx and mod[a]
     l=mp(float(L[j] if changed else rec.l[r,j]));d=mp(float(D[j] if changed else rec.d[r,j]))
     lc.append(down.sub(down.mul(l,v),up.mul(d,yu)));hc.append(up.sub(up.mul(l,v),down.mul(d,yl)))
   for block_pos in range(32):
    c0=mp(float(tar[block_pos,k]))
    for branch,acc in enumerate([acc0,acc1]):
     lo=hi=vals[block_pos]
     for a in range(len(jj)):
      z=qs[a][block_pos];other=int(z<0)
      lo=down.add(lo,down.mul(z,(hc if other else lc)[2*a+branch]))
      hi=up.add(hi,up.mul(z,(lc if other else hc)[2*a+branch]))
     ll=down.sub(c0,hi);hh=up.sub(c0,lo)
     small=zero if ll<=0<=hh else min(down.mul(ll,ll),down.mul(hh,hh))
     large=max(up.mul(ll,ll),up.mul(hh,hh))
     acc[0]=down.add(acc[0],down.mul(wg,small))
     acc[1]=up.add(acc[1],up.mul(wg,large))
 return down.sub(acc0[0],acc1[1]),up.sub(acc0[1],acc1[0])
def one_test(G,sel):
 if not sel:return 0.,0,0
 X=qd.parts(10,int(sel))[1:]
 mix=X@G.b
 Y=(mix<0.)*(1-ALL[sel])
 stage=((G.a[:,None]+mix+X@G.c)*X+mix*Y).sum(-1)
 k,j=np.unravel_index(stage.argmin(),stage.shape)
 return float(stage[k,j]),int(k),int((X[j]+Y[k,j])@PH)
def scoregrid(G):
 return G.utility()
def mincost(G,code):
 z=ALL[:,None];x=ALL*ALL[code]
 return (G.a@x.T)+np.einsum('nmp,mp->nm',ALL@G.b.swapaxes(1,2),x)+np.einsum('nmp,mp->nm',x@G.c,x)
