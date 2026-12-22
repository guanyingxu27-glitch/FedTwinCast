"""Independent 10-packet direction and boundary audit using archived byte-coded adjustments.
Conditional sample: first locked seed, all panels; at each of 14,19,24 pick lexicographically by
whether multiple histories, whether at least two legal steps, group, packet code. Never read the
error/safety flag to select a ray. Evaluate ALL steps and all masks. Zero is a no-change fallback.
"""
from panels import *
import review_sync as xlog
import itertools
def roots(rc,cc,count):
 nz=cc>0
 if not nz.any():return (0.,0.)
 return float(np.min(rc[nz]/cc[nz])),float((count@rc.sum(1))/(count@cc.sum(1)))
def audit_ray(bank,plan,pkt,pred,prior,obs,events,fit,t,sd,idx):
 p,inv,ix=reverse(prior,obs[:,:t-1],pkt,bank.C[t])
 labels,rows,_=qd.labels_of(p)
 pair=fit[labels].astype('f8')
 assert np.all((pair>=0)&(pair<=255))
 G=qd.contributions(plan,p,bank.weight,(pair[:,:,0]/127.,pair[:,:,1]/255.))
 orig,_=code_values(pkt,labels,(pair[:,:,0]/127.,pair[:,:,1]/255.))
 entries=[]
 for ev in events:
  r,sel=map(int,ev[1:3]);k=np.flatnonzero(labels==r)[0];which=np.flatnonzero(rows==k)
  if not sel or not ev[15]:continue
  entries.append((int(len(which)<2),int(ev[15]<2),r,sel,k,float(ev[15])))
 for _,_,r,sel,k,n in sorted(entries):
  idc=np.flatnonzero(rows==k);persons=ix[idc];cnt=p.weight[idc].astype('f8')
  base=orig[k].astype('i4');adjust=fit[r].astype('i4')-base
  on=ALL[sel,pkt.pos].astype(bool)
  alpha=admitted(on,base,adjust)
  assert len(alpha)==n
  r0,c0=direct_parts(G.rows(idc),sel)
  if not (c0>0).any():continue
  lo,hi=roots(r0,c0,cnt)
  direct=np.zeros((len(alpha),len(idc),1024));rd=np.zeros_like(r0);cd=np.zeros_like(c0)
  # Rebuild dense residuals from forward caches. Compress identical within-block masks only.
  for block,j in pkt.here:
   if not np.any(adjust[j]*on[j,None]):continue
   pos=pkt.pos[j];Q=pkt.Q[j];wt=bank.weight[block]
   different,mapback=np.unique(ALL[:,pos],axis=0,return_inverse=True)
   mapback=mapback.reshape(-1)
   for v,person in enumerate(persons):
    X=pred[person,block];Xq=Q@X
    def inc(buf):
     a=buf[:,0,None]/127.*pkt.A[j]-buf[:,1,None]/255.*Xq
     return np.einsum('ja,jb->jab',Q,a).reshape(len(j),-1)
    b0=inc(base[j]);R=(bank.C[t,block]-X).reshape(1,-1)-different@b0
    corr=different@(inc(base[j]+on[j,None]*adjust[j])-b0)
    rd[v]+=2*wt*np.einsum('ij,ij->i',R,corr)[mapback]
    cd[v]+=wt*np.einsum('ij,ij->i',corr,corr)[mapback]
    bnorm=np.einsum('ij,ij->i',R,R)
    for a,l in enumerate(alpha):
     words=base[j]+l*on[j,None]*adjust[j]
     assert np.max(abs(words-np.rint(words)))<1e-9 and np.min(words)>=-1e-9 and np.max(words)<255+1e-9
     nr=(bank.C[t,block]-X).reshape(1,-1)-different@inc(np.rint(words))
     ds=(np.einsum('ij,ij->i',nr,nr)-bnorm)
     direct[a,v]+=wt*ds[mapback]
  dl,dh=roots(rd,cd,cnt)
  # Identity branches are exact ties, including no affected record in that mask.
  direct[:,cd==0]=0.
  analytical=alpha[:,None,None]*(alpha[:,None,None]*c0-r0)
  observed=direct.max((1,2));expected=alpha<=lo
  wavg=direct.mean(2)@cnt/cnt.sum();err=float(np.max(abs(analytical-direct)))
  s=int(np.sum(expected!=(observed<=0)));c=int(np.sum((alpha<hi)!=(wavg<0)))
  assert np.all(observed>=0.)
  def last(z):return float(max(alpha[z],default=0.))
  return dict(model=os.environ['CSIZE'],task=TASK,seed=sd,link=idx,t=t,group=r,packets=sel,loss=100*(1-float(obs.mean())),
       n=int(sum(cnt)),histories=len(cnt),steps=len(alpha),pairs=len(alpha)*len(cnt)*1024,
       analytical_safe=lo,dense_safe=dl,analytical_mean=hi,dense_mean=dh,
       abs_safe=abs(dl-lo),abs_mean=abs(dh-hi),legal_safe=last(expected),legal_full=last(observed<=0),
       legal_mean=last(alpha<hi),legal_mean_full=last(wavg<0),max_abs_delta=err,sign_mismatch=s,mean_disagree=c,
       harmful_steps=int((observed>0).sum()),mixed=int(((observed>0)&(wavg<0)).sum()))
 return None
def run():
 sz=os.environ['CSIZE'];seed=62001
 label='boundary_'+sz+'_'+TASK
 if (xlog.OUT/(label+'.json')).exists():return
 bank=taskbank(seed);links0=links()[1];plans=load_plans(O/f'plans_{seed}.npz')
 packets=[Packet.parse(b.encode(p,i),i) for i,p in enumerate(plans,1)]
 info=[];missing=[];sources={}
 for i,obs in enumerate(links0):
  f=O/'main'/f'{seed}_{i:02d}.npz';sources[str(i)]=pdigest(f)
  assert sources[str(i)]==json.loads(f.with_suffix('.json').read_text())['sha']
  with np.load(f) as z:events=z['events'];edit=z['fit']
  st=b.initial(24,bank)
  for t,raw in enumerate(packets,1):
   if t in (14,19,24):
    pred=st[0]+RHO*st[1]
    q=audit_ray(bank,plans[t-1],raw,pred,packets[:t-1],obs,events[events[:,0]==t],edit[t-14],t,seed,i)
    if q is None:missing.append([i,t])
    else:info.append(q)
   st=raw.forward(st,obs[:,t-1])
 assert len(info)+len(missing)==45
 print('RAY',sz,TASK,len(info),len(missing),max(x['abs_safe'] for x in info),sum(x['sign_mismatch'] for x in info),flush=True)
 xlog.write(label,{'boundary':info},dict(audit=pdigest(Path(__file__)),inputs=sources,skipped=missing))
if __name__=='__main__':run()
