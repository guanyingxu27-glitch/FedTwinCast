"""FedTwinCast storage and original gain generator. Existing forecast policy."""
import os,sys,math,struct,zlib,functools,time
from pathlib import Path
from dataclasses import dataclass,replace
import numpy as np
from scipy.optimize import linear_sum_assignment
from common import load,O,R,V,RANK
BETA=np.array([0,64,128,192,224,255],dtype='u1')
WIDTH=1208
PAID=(1,1,3,6,5,5,5,5,5,5)
HEAD=struct.Struct('<HHHBB')
INFO=struct.Struct('<IIeBBI')
H=10
def sym(M):return (M+M.swapaxes(-1,-2))*.5
def index(m):return (m*np.arange(1,m.shape[-1]+1)).max(-1)
def state(task,seed):return (load(O/f'intent_a_{seed}.npz'),)

# ----- R190/blocks.py -----
GROUPS=8;COL=V//GROUPS;RPP=6
@dataclass(frozen=True)
class Config:
    model:str='moment'     # moment, mean, hybrid, carry, latest, anchor, age4
    metric:str='weighted'  # weighted, gram, act, raw, root
    link:str='markov'     # iid, markov, sync, histogram
    alloc:str='match'     # match, sort, rotation
    beta:str='auto'
    mix:bool=True
    decay:float=.75
    velocity:str='fit'
    omega:float=.5
    rpp:int=RPP
    def rho(self):return float(np.float16(self.decay))
    def weight(self):return self.omega if self.rho() else 0.
@dataclass
class Model:
    C:np.ndarray
    L:np.ndarray
    inv:np.ndarray
    order:np.ndarray
    weight:np.ndarray
    offset:np.ndarray
    z:dict
    def decode(self,X):
        b=self.inv@X
        Y=b.swapaxes(-3,-2).reshape((*X.shape[:-3],RANK,V))
        return (Y[...,np.argsort(self.order)]+self.offset).astype('f')
    def init_cost(self):
        g=len(self.L) if np.any(self.L!=self.L[:1]) else 1
        return (g*RANK*(RANK+1)*2 if np.any(self.L!=np.eye(RANK)) else 0)+(V*2 if not np.array_equal(self.order,np.arange(V)) else 0)
def model(task,seed,metric='weighted',z=None):
    if z is None:z=state(task,seed)[-1]
    s=load(O/f'sens_{task}_{seed}.npz')
    order=s['order'].astype('i4')
    row=s['rowgram'];trace=np.trace(row,axis1=1,axis2=2)
    weight=trace/trace.mean()
    assert np.array_equal(np.sort(order),np.arange(V))
    scale=np.trace(z['G'])
    if metric=='gram':
        mat=row*(scale/trace)[:,None,None]
    elif metric in ('weighted','root','act','raw','shared','blind'):
        if metric in ('act','raw','blind'):weight=np.ones_like(weight)
        if metric=='root':weight=np.sqrt(weight)
        if metric=='blind':order=np.arange(V)
        center=row.sum(0)*scale/trace.sum() if metric=='shared' else z['G']
        mat=np.broadcast_to(center,row.shape)
    else:raise KeyError(metric)
    L=np.linalg.cholesky(mat+.001*scale*np.eye(RANK)/RANK).swapaxes(1,2)
    L=L.astype('f8') # no FP32 Cholesky rounding
    if metric=='raw':L[:]=np.eye(RANK)
    offset=z['B'][0].astype('f8')
    b=(z['B'].astype('f8')-offset)[...,order]
    C=L@b.reshape(len(b),RANK,GROUPS,COL).swapaxes(1,2)
    obj=Model(C,L,np.linalg.inv(L),order,weight,offset,z)
    np.testing.assert_allclose(obj.decode(C),z['B'],atol=1.e-8)
    return obj

def quant4(X):
    a=X.reshape(*X.shape[:-1],COL//64,64)
    scale=(np.max(abs(a),axis=-1)/7.).clip(2**-24,65500).astype('f2')
    code=np.rint(a/scale[...,None]).clip(-7,7).astype('i1')
    return (code*scale.astype('f8')[...,None]).reshape(X.shape),scale,code.reshape(X.shape)
def quant_dir(U):
    raw=np.rint(U/np.max(abs(U),axis=-2,keepdims=True)*127.).clip(-127,127).astype('i1')
    q=raw.astype('f8');q/=np.linalg.norm(q,axis=-2,keepdims=True)
    return raw,q

# ----- R190/blocks.py -----
def crossrow(D,A):
    # D[b,g,i,d] times A[s,g,i,d] by independent block and row.
    return np.einsum('bgid,sgid->bgis',D,A,optimize=False)
def energies(q,W):
    return np.einsum('gri,sgri->gis',q,W@q)

# ----- R190/blocks.py -----
def choose(score,allocation,rpp):
    # score[beta,g,i,h], assignment capacity per datagram = rpp.
    n,g,r,H=score.shape
    sizes=np.broadcast_to(np.asarray(rpp,dtype='i4'),H)
    assert min(sizes)>0
    N=int(np.sum(sizes))
    z=score.reshape(n,g*r,H)
    best=z.max(0)
    slots=np.repeat(np.arange(H),sizes)
    if allocation=='match':
        pos,row=linear_sum_assignment(-best[:,slots].T);assert np.array_equal(pos,np.arange(N))
    elif allocation=='sort':
        row=np.argsort(-best[:,0],kind='stable')[:N]
    elif allocation=='rotation':
        row=np.arange(N)%g*r+np.arange(N)//g
    else:raise ValueError(allocation)
    b=np.argmax(z[:,row,slots],axis=0)
    val=z[b,row,slots].sum()
    return row//r,row%r,slots+1,b,val

# ----- R190/cohort.py -----
def average(A,weights):
    return (weights@A.reshape(len(A),-1)).reshape((len(weights),*A.shape[1:]))
def expand(mu,cv,want=True):
    return mu@mu.swapaxes(-1,-2)+cv if want else mu@mu.swapaxes(-1,-2)
def blend(mu,cv,rev):
    M=average(expand(mu,cv),rev)
    u=average(mu,rev)
    return u,sym(M-u@u.swapaxes(-1,-2))
def init(dx,H,rho):
    start=np.concatenate([dx,dx],axis=1) if rho else dx
    u=np.broadcast_to(start,(H+1,*start.shape))
    cov=np.zeros((*u.shape[:-1],u.shape[-2]))
    return u,cov

# ----- R190/cohort.py -----
def predict(mu,S,delta,dx,rho):
    if not rho:return mu+delta,S
    # u_post=[E';F']; the client first takes its autonomous velocity step.
    step=delta-rho*dx
    u=mu.copy();u[:,:,RANK:]*=rho
    u[:,:,RANK:]+=step;u[:,:,:RANK]+=u[:,:,RANK:]
    cv=S.copy();cv[:,:,RANK:,:]*=rho;cv[:,:,:,RANK:]*=rho
    cv[:,:,:RANK,:]+=cv[:,:,RANK:,:];cv[:,:,:,:RANK]+=cv[:,:,:,RANK:]
    return u,sym(cv)

# ----- R190/cohort.py -----
def expected(mu,S,p,weights):
    n,g,r,_=mu.shape
    v=np.einsum('sgij,sgij->sgi',mu,mu)+np.diagonal(S,axis1=-1,axis2=-2)
    v=v.reshape(n,g,r//RANK,RANK).sum(-1)
    ans=np.einsum('s,g,sgc->c',p,weights,v)
    return (float(ans[0]),float(ans[-1]) if len(ans)>1 else 0.)

# ----- R190/rejoin.py -----
@dataclass(frozen=True)
class Setting(Config):
    link:str='sync'
    depth:int=2
    refresh:float=.875
    shrink:float=8.
    velocity:str='.25'
    omega:float=.5
    behavior:str='physical' # physical, fixed-law, identity, allocation-only
def classes(H,depth):
    # 0 = not yet contacted (merged with zero if depth is zero). 1..H = positive.
    S=H+1+depth
    lost=np.zeros(S,'i4')
    if depth:
        lost[1:H+1]=H+1
        lost[H+1:]=np.minimum(np.arange(H+1,S)+1,S-1)
    return S,lost
def advance(last,k,lost):
    return np.where(k>0,k,lost[last])
def counts_at(last,k,S,H):
    return np.bincount(last*(H+1)+k,minlength=S*(H+1)).reshape(S,H+1)

# ----- R190/rejoin.py -----
def push_joint(J,lost):
    S,R=J.shape;H=R-1
    joint=np.zeros((S,S))
    joint[:,1:H+1]=J[:,1:]
    joint[np.arange(S),lost]=J[:,0]
    return joint
def predict_posterior(mu,cv,J):
    w=J.sum(0)
    rev=np.divide(J.T,w[:,None],where=w[:,None]>0,out=np.zeros_like(J.T))
    u,s=blend(mu,cv,rev)
    return w,u,s

# ----- R190/rejoin.py -----
def law(p,C,counts,cfg):
    if cfg.behavior=='fixed-law':P=C
    else:P=(counts+cfg.shrink*C)/(counts.sum(1,keepdims=True)+cfg.shrink)
    return p[:,None]*P

# ----- R190/sideinfo.py -----
LAM=127.;DEL=255.
@dataclass(frozen=True)
class Side(Setting):
    depth:int=1
    selector:str='previous' # or arrival, or common
    reg:str='dual'          # dual, tied, or pooled (single gain pair per broadcast record)
    basis:str='both'
    center:str='shared'
    polish:int=0
@dataclass
class Message:
    Q:np.ndarray
    raw:np.ndarray
    m:np.ndarray
    lam:np.ndarray
    delta:np.ndarray
    g:np.ndarray
    i:np.ndarray
    start:np.ndarray
    diag:np.ndarray
    chosen:np.ndarray
    wire_scale:np.ndarray=None
    wire_code:np.ndarray=None
def positive(num,den):
    return np.divide(num,den,out=np.zeros(np.broadcast_shapes(num.shape,den.shape)),where=den>1.e-25)
def utility(l,d,A,B,D,f,g,c):
    return 2.*(l*f-d*g)-c*(l*l*A-2*l*d*B+d*d*D)
def solve_box(A,B,D,f,g,c,quant=True,reg='dual',a=None):
    # A=||m||^2; B=E <m,x>; D=E||x||^2
    # f=E <m,e+omega*kappa*F>; g=E <x,e+omega*kappa*F>.
    # Interior plus all boundary optima determine the continuous maximum.
    top=np.zeros_like(B);bestL=top.copy();bestD=top.copy()
    lm=255./LAM
    def submit(l,d):
        nonlocal top,bestL,bestD
        if quant:l=np.rint(l*LAM)/LAM;d=np.rint(d*DEL)/DEL
        z=utility(l,d,A,B,D,f,g,c)
        ok=z>top
        top=np.where(ok,z,top);bestL=np.where(ok,l,bestL);bestD=np.where(ok,d,bestD)
    if reg=='tied':
        assert a is not None
        l=positive(f-a*g,c*(A-2*a*B+a*a*D)).clip(0.,1.)
        if quant:l=np.rint(l*LAM)/LAM
        submit(l,a*l)
    else:
        det=np.maximum(A*D-B*B,0.)
        l=positive(D*f-B*g,c*det).clip(0.,lm)
        d=positive(B*f-A*g,c*det).clip(0.,1.)
        submit(l,d)
        for l0 in (0.,lm):submit(l0,positive(l0*B-g/c,D).clip(0.,1.))
        for d0 in (0.,1.):submit(positive(f/c+d0*B,A).clip(0.,lm),d0)
        if quant:
            submit(bestL,positive(bestL*B-g/c,D).clip(0.,1.))
            submit(positive(f/c+bestD*B,A).clip(0.,lm),bestD)
            if a is not None:submit(1.,a)
    return bestL,bestD,top
def inputs_by_label(u,cv,J,cfg):
    # Each column h is the mass receiving slot h conditional on the decoder's selector.
    weighted=np.cumsum(J[:,::-1],axis=1)[:,::-1][:,1:].copy()
    if cfg.selector=='previous':return u,cv,weighted
    if cfg.selector=='arrival':
        p,a,b=predict_posterior(u,cv,J)
        k=np.arange(len(p))
        return a,b,p[:,None]*(k[:,None]>=k[None,1:])
    if cfg.selector=='common':
        p,a,b=predict_posterior(u,cv,weighted[:,:1])
        return a,b,weighted.sum(0,keepdims=True)
    raise KeyError(cfg.selector)
def parts(C,mu,cov,reach,cfg):
    M=expand(mu,cov,cfg.model!='mean')
    u=M[:,:,:RANK,:RANK];w=cfg.weight();v=float(cfg.velocity)
    if w:
        if cfg.basis=='both':u=u+w*M[:,:,RANK:,RANK:]
        elif cfg.basis=='fused':
            r=w*v
            u=u+r*(M[:,:,RANK:,:RANK]+M[:,:,:RANK,RANK:])+r*r*M[:,:,RANK:,RANK:]
    metric=np.einsum('k,kgij->gij',reach[:,0],u)
    directions=np.linalg.eigh(sym(metric))[1][:,:,::-1]
    raw,q=quant_dir(directions);qt=q.swapaxes(1,2)
    y=qt@C
    mean_e=qt@mu[:,:,:RANK]
    mean_x=y[None]-mean_e
    norm_e=energies(q,M[:,:,:RANK,:RANK])[None]
    strike=mean_e.copy()
    a=norm_e.copy()
    if w:
        strike+=w*v*(qt@mu[:,:,RANK:])
        a+=w*v*energies(q,M[:,:,RANK:,:RANK])[None]
    g=crossrow(y[None],strike)-a
    D=np.maximum(norm_e-2.*crossrow(y[None],mean_e)+np.einsum('gid,gid->gi',y,y)[None,:,:,None],0.)
    if cfg.selector=='previous' and cfg.depth:
        # A previously uncontacted receiver has x=0 by construction.
        g[...,0]=0.;D[...,0]=0.;mean_x[0]=0.
    centers=[0] if cfg.center=='shared' else [0,reach.shape[1]-1]
    grids=[];targets=[]
    for h in centers:
        val=reach[:,h]
        if val.sum()<1.e-14:continue
        avg=np.einsum('k,kgid->gid',val/val.sum(),mean_x)
        code=BETA if cfg.beta=='auto' else np.array([int(cfg.beta)],'u1')
        if h:code=code[code>0]
        if not len(code):continue
        targets.append(y[None]-(code.astype('f8')/255.)[:,None,None,None]*avg[None])
        grids.append(code)
    grid=np.concatenate(grids)
    m,scales,qcodes=quant4(np.concatenate(targets))
    f=crossrow(m,strike);B=crossrow(m,mean_x)
    A=np.einsum('bgid,bgid->bgi',m,m)[...,None]
    return q,raw,m,grid,(A,B,D,f,g),scales,qcodes
def plane(score,reach,weights):
    # Linear summation over possible selectors for each prospective first delivery slot.
    return weights[None,:,None,None]*(score@reach)
def exact_value(plan,C,mu,cov,reach,w,cfg):
    """True value for rounded records including direction cross terms."""
    c=1.+cfg.weight()*float(cfg.velocity)**2
    value=0.
    for g in range(GROUPS):
        ids=np.flatnonzero(plan.g==g)
        if not len(ids):continue
        i=plan.i[ids];q=plan.Q[g][:,i]
        k=plan.start[ids]-1
        E=q.T@mu[:,g,:RANK]
        X=(q.T@C[g])[None]-E
        T=E
        if cfg.weight():T=T+cfg.weight()*float(cfg.velocity)*(q.T@mu[:,g,RANK:])
        lm=plan.lam[:,g,i]
        dm=plan.delta[:,g,i]
        d=lm[...,None]*plan.m[g,i]-dm[...,None]*X
        cv=cov[:,g,:RANK,:RANK]
        cross=cv
        if cfg.weight():cross=cross+cfg.weight()*float(cfg.velocity)*cov[:,g,RANK:,:RANK]
        linear=np.einsum('sij,sij->si',T,d)+dm*np.diagonal(q.T@cross@q,axis1=1,axis2=2)
        gram=d@d.swapaxes(1,2)+(dm[:,:,None]*dm[:,None,:])*(q.T@cv@q)
        first=reach[:,k];pair=reach[:,np.maximum.outer(k,k)]
        benefit=2.*np.sum(first*linear)-c*np.sum(pair*gram*(q.T@q)[None])
        value+=benefit*w[g]
    return float(value)
def decide_side(C,u,cv,J,cfg,w,certificate=True):
    assert cfg.selector in ('previous','arrival') or cfg.selector=='common'
    assert cfg.model in ('mean','moment')
    assert 0.<=float(cfg.velocity)<=1.
    mu,cov,reach=inputs_by_label(u,cv,J,cfg)
    q,raw,m,grid,params,scales,qcodes=parts(C,mu,cov,reach,cfg)
    c=1.+cfg.weight()*float(cfg.velocity)**2
    a=(1.-grid.astype('f8')/255.)[:,None,None,None]
    if cfg.reg=='pooled':
        assert cfg.selector=='previous'
        # For slot h, aggregate the five quadratic terms over receiving groups
        # BEFORE maximizing. This grants the population estimate and optimal
        # slot-specific coefficients without using any receiver-side group label.
        merged=[np.broadcast_to(x,x.shape[:-1]+(len(reach),))@reach for x in params]
        l,d,gain=solve_box(*merged,c,True,'dual',a)
        g,i,start,b,val=choose(gain*w[None,:,None,None],cfg.alloc,cfg.rpp)
    else:
        l,d,gain=solve_box(*params,c,True,cfg.reg,a)
        g,i,start,b,val=choose(plane(gain,reach,w),cfg.alloc,cfg.rpp)
    L=np.zeros((len(mu),GROUPS,RANK));D=L.copy();Y=np.zeros_like(C)
    if cfg.reg=='pooled':
        L[:,g,i]=l[b,g,i,start-1];D[:,g,i]=d[b,g,i,start-1]
    else:
        L[:,g,i]=l[b,g,i].T;D[:,g,i]=d[b,g,i].T
    Y[g,i]=m[b,g,i]
    if cfg.selector=='previous' and cfg.depth:D[0]=0.
    top=0.;low=0.
    if certificate:
        small=np.linalg.eigvalsh(q.swapaxes(1,2)@q)[:,0].clip(0.,1.)
        low=small.min()
        _,_,bound=solve_box(*params,c*small[None,:,None,None],False)
        top=choose(plane(bound,reach,w),'match',cfg.rpp)[-1]
    plan=Message(q,raw,Y,L,D,g,i,start,None,grid[b])
    plan.wire_scale=scales[b,g,i].copy();plan.wire_code=qcodes[b,g,i].copy()
    true=exact_value(plan,C,mu,cov,reach,w,cfg)
    if certificate and cfg.model=='moment' and cfg.selector!='common':
        assert true<=top+1.e-6*max(1.,abs(top)),(true,top)
    plan.diag=np.array([val,true,top,low])
    if cfg.polish:
        raise ValueError('This implementation uses the published unpolished packet plan only.')
    return plan

# ----- R190/side_replay.py -----
def active(plan,H):
    a=np.full((GROUPS,RANK),H+1,'i4')
    a[plan.g,plan.i]=plan.start
    return a
def label(s,k,cfg):
    if cfg.selector=='previous':return s
    if cfg.selector=='arrival':return k
    return np.zeros_like(s)
def fields(plan,previous,k,slots,cfg):
    ix=label(previous,k,cfg)
    mask=slots[None]<=k[:,None,None]
    return plan.lam[ix]*mask,plan.delta[ix]*mask
def branch(plan,C,u,cv,s,k,slots,cfg):
    l,d=fields(plan,s,k,slots,cfg)
    q=plan.Q;qt=q.swapaxes(1,2)
    T0=-(q*d[:,:,None,:])@qt
    D=q@(d[...,None]*(qt@C)-l[...,None]*plan.m)
    if cfg.rho():
        v=float(cfg.velocity)
        D=np.concatenate((D,D*v),axis=2)
        T0=np.concatenate((T0,T0*v),axis=2)
    T=np.broadcast_to(np.eye(T0.shape[2]),(*T0.shape[:-1],T0.shape[2])).copy()
    T[...,:RANK]+=T0
    return T@u[s]+D,sym(T@cv[s]@T.swapaxes(-1,-2))
def filter_side(plan,C,u,cv,J,lost,cfg):
    S=len(u);H=J.shape[1]-1
    p=push_joint(J,lost).sum(0)
    slots=active(plan,H)
    out=np.zeros_like(u);mom=np.zeros_like(cv)
    s,k=np.nonzero(J>0)
    for start in range(0,len(k),6):
        sel=slice(start,start+6)
        ss=s[sel];kk=k[sel]
        group=advance(ss,kk,lost)
        prob=J[ss,kk]/p[group]
        v,G=branch(plan,C,u,cv,ss,kk,slots,cfg)
        G+=v@v.swapaxes(-1,-2)
        for i,z in enumerate(group):
            out[z]+=prob[i]*v[i];mom[z]+=prob[i]*G[i]
    return p,out,sym(mom-out@out.swapaxes(-1,-2))

# ----- R190/side_replay.py -----
class History:
    def __init__(self,bank,cfg,prior):
        assert cfg.selector!='common'
        self.H=H=len(cfg.rpp)
        self.S,self.lost=classes(H,cfg.depth)
        self.w=bank.weight;self.prior=prior;self.cfg=cfg
        self.p=np.eye(self.S)[0];self.counts=np.zeros((self.S,H+1))
        self.h=0;self.pending=None;self.prev=bank.C[0].copy()
    def release(self,C,certificate=True):
        assert self.pending is None
        cfg=self.cfg;dx=C-self.prev;P=self.prior[self.h]
        J=law(self.p,P,self.counts,cfg)
        if self.h==0:u,Sg=init(dx,self.S-1,cfg.rho())
        else:u,Sg=predict(self.u,self.cv,dx,self.delta,cfg.rho())
        plan=decide_side(C,u,Sg,J,cfg,self.w,certificate)
        pre=expected(u,Sg,self.p,self.w)
        mu,cv,reach=inputs_by_label(u,Sg,J,cfg)
        posgain=exact_value(plan,C,mu,cv,reach,self.w,replace(cfg,omega=0.))
        self.forecast=np.r_[pre[0],pre[0]-posgain,pre[1],posgain,plan.diag]
        self.h+=1;self.delta=dx;self.prev=C.copy();self.pending=(u,Sg,J,plan)
        return plan
    def observe(self,raw=None):
        u,cv,J,plan=self.pending;self.pending=None
        cfg=self.cfg
        if cfg.link=='sync':
            assert raw is not None and raw.shape==J.shape
            J=raw/raw.sum()
            np.testing.assert_allclose(J.sum(1),self.p,atol=1.e-10)
            self.counts=cfg.refresh*self.counts+raw
            if cfg.depth:self.counts[0]=0.
        elif cfg.link=='forecast':assert raw is None
        else:raise ValueError(cfg.link)
        self.p,self.u,self.cv=filter_side(plan,self.prev,u,cv,J,self.lost,cfg)
        self.post=np.r_[expected(self.u,self.cv,self.p,self.w),self.p[0]]
        if raw is None:np.testing.assert_allclose(self.post[0],self.forecast[1],atol=1.e-6,rtol=1.e-7)

# ----- R190/campus_policy.py -----
def smooth_prior(seq,horizon=24):
    # [session, time], avoid joining the end of one physical capture to another.
    assert seq.ndim==2
    n=seq.shape[1]+1-horizon
    assert n>=1
    last=np.zeros(len(seq)*n,'i4');tr=[]
    for t in range(horizon):
        sample_=seq[:,t:t+n].ravel()
        J=counts_at(last,sample_,12,H)/len(last)
        q=.999*J.sum(0)+.001/11
        A=J+.0001*q
        tr.append(A/A.sum(1,keepdims=True))
        last=advance(last,sample_,classes(10,1)[1])
    return np.stack(tr)

# ----- R190/side_wire.py -----
VER=195
def size_class(cfg):
    assert cfg.selector in ('previous','arrival') and cfg.depth in (0,1)
    assert len(cfg.rpp)<=10 and min(cfg.rpp)>=1 and max(cfg.rpp)<=6
    return len(cfg.rpp)+1+(cfg.depth if cfg.selector=='previous' else 0)
def codeid(cfg):
    return (cfg.depth<<1)+int(cfg.selector=='arrival')+(int(round(float(cfg.velocity)*256))<<8)
def pack_msg(plan,t,cfg,anchor,metric,epoch=1):
    n=size_class(cfg);H=len(cfg.rpp)
    assert plan.lam.shape==plan.delta.shape==(n,GROUPS,RANK)
    assert abs(round(float(cfg.velocity)*256)/256.-float(cfg.velocity))<1.e-10
    frames=[]
    for j,r in enumerate(cfg.rpp,1):
        buf=bytearray(INFO.pack(anchor,metric,cfg.rho(),r,GROUPS,codeid(cfg)))
        for loc in np.flatnonzero(plan.start==j):
            g=plan.g[loc];i=plan.i[loc]
            # State zero means no previous contact. Its x is identically zero.
            # For arrival indexing k=0 cannot use any row. If depth=0, encode all 11 deltas.
            a=np.rint(plan.lam[:,g,i]*LAM)
            d=np.rint(plan.delta[:,g,i]*DEL)
            if cfg.depth and cfg.selector=='previous':
                assert d[0]==0;d=d[1:]
            assert min(a)>=0 and max(a)<=255 and min(d)>=0 and max(d)<=255
            buf.append(g*RANK+i)
            buf+=a.astype('u1').tobytes().ljust(12,b'\0')
            buf+=d.astype('u1').tobytes().ljust(11,b'\0')
            buf+=plan.raw[g,:,i].astype('i1').tobytes()
            y,scale,code=quant4(plan.m[g,i])
            if not np.array_equal(y,plan.m[g,i]):
                scale,code=plan.wire_scale[loc],plan.wire_code[loc]
                assert scale.shape==(4,) and scale.dtype==np.float16 and code.shape==(256,)
                assert np.all(np.abs(code)<=7)
                print("ORIGINAL_CODE",t,j,int(g),int(i),int((y!=plan.m[g,i]).sum()),float(np.max(abs(y-plan.m[g,i]))),flush=True)
                y=(scale.astype('f8')[:,None]*code.reshape(4,64)).reshape(256)
            np.testing.assert_array_equal(y,plan.m[g,i])
            vec=(code+7).astype('u1')
            buf+=scale.astype('<f2').tobytes()+(vec[::2]*16+vec[1::2]).tobytes()
        h=HEAD.pack(epoch,t,VER,j,H)
        f=h+struct.pack('<I',zlib.crc32(h+buf))+buf
        frames.append(f)
        assert len(f)+28==56+192*r<=WIDTH
    return frames

# ----- R190/erasure_controls.py -----
def sparse_payload(frames,t,cfg,X,V0,previous,anchor=71,metric=13,epoch=1):
    """Real decoder for independently received records. Gaps are legal."""
    v=V0*cfg.rho();x=X+v;y=x.copy();seen=set();last=0;used=0
    for j,(f,r) in enumerate(zip(frames,cfg.rpp),1):
        if f is None or len(f)!=28+192*r:continue
        if HEAD.unpack_from(f)!=(epoch,t,VER,j,10):continue
        if zlib.crc32(f[:8]+f[12:])!=struct.unpack_from('<I',f,8)[0]:continue
        if INFO.unpack_from(f,12)!=(anchor,metric,cfg.rho(),r,GROUPS,codeid(cfg)):continue
        ans=[]
        for h in range(28,len(f),192):
            row=f[h];g=row//RANK
            l=f[h+1+previous]/LAM
            d=f[h+12+previous]/DEL if previous else 0.
            Q=np.frombuffer(f,'i1',count=32,offset=h+24).astype(X.dtype)
            scale=np.frombuffer(f,'<f2',count=4,offset=h+56).astype(X.dtype)
            raw=np.frombuffer(f,'u1',count=128,offset=h+64)
            if (row in seen or not Q.any() or not np.isfinite(scale).all() or min(scale)<=0 or
                      np.any(raw>>4==15) or np.any((raw&15)==15)):raise ValueError('invalid record')
            Q/=np.linalg.norm(Q)
            val=np.empty(256,X.dtype);val[::2]=raw>>4;val[1::2]=raw&15
            val=(val-7)*np.repeat(scale,64)
            ans.append((g,np.outer(Q,l*val-d*(Q@x[g]))))
            seen.add(row)
        last=j;used+=len(ans)
        for g,s in ans:
            y[g]+=s;v[g]+=float(cfg.velocity)*s
    return y,v,last,used

# ----- R190/state_replay.py -----
def view(plan):
    rows=[]
    for g in range(GROUPS):
        sub=plan.g==g
        if not sub.any():continue
        i=plan.i[sub]
        rows.append((g,plan.start[sub]-1,plan.Q[g][:,i].copy(),plan.m[g,i],plan.lam[:,g,i],plan.delta[:,g,i]))
    return rows
def fast_action(state,atoms,mask,cfg,lost):
    X,V0,s=state
    V0*=cfg.rho();X+=V0
    for g,k,q,m,l,d in atoms:
        on=mask[:,k]
        z=((l[s]*on)[...,None]*m-(d[s]*on)[...,None]*(q.T@X[:,g]))
        x=q@z
        X[:,g]+=x
        V0[:,g]+=float(cfg.velocity)*x
    return X,V0,advance(s,index(mask),lost)

# ----- R190/state_replay.py -----
def initial(n,b):
    X=np.zeros((n,*b.C[0].shape))
    return X,X.copy(),np.zeros(n,'i4')

CFG=replace(Side(),link='forecast',rpp=PAID)
LOST=classes(10,1)[1]
def encode(plan,t):return pack_msg(plan,t,CFG,71,13)
def bank(seed):return model('intent',seed)
