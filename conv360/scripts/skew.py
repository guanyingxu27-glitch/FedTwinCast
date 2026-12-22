"""Frozen stress test of the effect of non-IID training assignments. See SKEW.txt."""
from viewtrain import *
import argparse,fcntl,math
import shapeopt as so
root=DIR/'skew_test'/SZ/TASK
expath=DIR/'shared_range'/SZ/TASK/'selection.json'
protocol=sha(S/'SKEW.txt')
order=['avg','right','ffa','flex','rot','fedex','fedotab','fedsb','shaped']
alphas={'a10':.10,'a100':1.}
def sources():return {**book(),**{k:sha(S/k) for k in ('uplink.py','rankpush.py','shapeopt.py','skew.py')}}
def allocation(d,alpha,rngseed):
 z=d.meta;K=int(z[:,3].max())+1
 assert K=={'massive':60,'clinc':150,'banking':77}[TASK]
 random=np.random.default_rng(rngseed)
 dest=np.full(len(z),-1,'i8')
 for j in ([1,2] if TASK=='massive' else [0]):
  take_ids=(z[:,1]==1)
  if TASK=='massive':take_ids &= z[:,2]==j
  ids=np.flatnonzero(take_ids);width=32 if j else 64
  side=32 if j==2 else 0
  prior=random.dirichlet(np.full(width,alpha),size=K)
  counts=np.zeros(width,'i')
  for item in random.permutation(ids):
   w=prior[z[item,3]]*(counts<math.ceil(len(ids)/width))
   slot=random.choice(width,p=w/w.sum());counts[slot]+=1;dest[item]=side+slot
  assert min(counts)>0
 assert np.array_equal(dest>=0,z[:,1]==1)
 return dest
def change_batches(d,seed,full,group):
 owner,active,_=full
 assert np.array_equal(allocation(d,.35,1789),d.clients)
 dest=allocation(d,alphas[group],629001+seed)
 pool=[np.flatnonzero((d.meta[:,1]==1)&np.isin(dest,np.flatnonzero(owner==i)))for i in range(24)]
 rng=np.random.default_rng(835103+seed)
 batches=np.array([[[rng.choice(pool[i],8,replace=False)for i in team]for j in range(2)]for team in active])
 assert np.array_equal(owner[dest[batches]],np.broadcast_to(active[:,None,:,None],batches.shape))
 k=int(d.meta[:,3].max())+1
 freq=np.stack([np.bincount(d.meta[x,3],minlength=k) for x in pool])
 return (owner,active,batches),dest,freq
def file(group,seed,m):return root/group/(m+'_'+str(seed)+'.npz')
def ok(p,sd,group,m):
 if not p.with_suffix('.json').exists():return False
 q=json.loads(p.with_suffix('.json').read_text())
 assert q['sha']==sha(p) and q['plan']==protocol and q['codes']==sources() and q['confirm']==sha(expath)
 assert q['seed']==sd and q['size']==SZ and q['task']==TASK and q['method']==m and q['assignment']==group
 return True
class Reallocation(Paired):
 def __init__(self,d,seed,group):
  super().__init__('held',seed,d)
  self.group=group
  self.schedule,self.shards,self.freq=change_batches(d,seed,self.config[-1],group)
  self.config=(*self.config[:-1],self.schedule)
  self.roster=hashfields(*self.schedule)
  self.extra=json.loads(expath.read_text())
  assert self.extra['primary']==sha(sealed())
 def rerun(self,alias):
  n=360;mode='held';seed=self.seed
  m='fedtwincast' if alias=='shaped' else alias
  dest=file(self.group,seed,alias)
  d=self.d;view=self.view;fp_events.clear();tbegin=time.perf_counter()
  bank,A,B,head,(owner,active,batches)=self.config
  roster=self.roster
  if alias=='shaped':
   idx=int((SZ,TASK)!=('q30','banking'))
   lr0=(.004,.012)[idx]
  else:
   idx=self.extra['choice'][m];lr0=self.extra['rates'][m][idx]
  init=[sizebase(head),view.cost]
  a=A;b0=B;pin=None
  anchor=view.batch(np.flatnonzero(d.meta[:,1]==0)[:32])
  with torch.no_grad():original=view.logits(d,anchor,A,B,head)
  check=original
  if m=='ffa':
   pin=(A,B)
   a=gpu32(np.random.default_rng(202601+seed).uniform(-len(A)**-.5,len(A)**-.5,size=(len(A),32)))
   b0=torch.zeros_like(B);init.append(SZ_A)
   check=view.logits(d,anchor,a,b0,head,pin)
  elif m in ('avg','flex','rot'):
   check=view.logits(d,anchor,a,b0,head,pin)
  elif m=='fedsb':
   if self.sub is None:self.sub=view.subspace(A,B,head)
   a,b0,ratio=self.sub
   middle=torch.zeros(32,32,device='cuda');pin=(A,B);init.append(SZ_AB)
   check=view.logits(d,anchor,a,middle@b0,head,pin)
  elif m=='fedex':
   residual=torch.zeros(len(A),2048,device='cuda')
   check=view.logits(d,anchor,A,B,head,(residual,))
  elif m=='fedotab':
   La=A.repeat(24,1,1);Lb=B.repeat(24,1,1)
   check=view.logits(d,anchor,La[0],Lb[0],head)
  elif m in ('right','fedtwincast'):
   prev=B;wire=None
   server=(so.Shaped(B,lr0,so.Spectral(4,2,1.),so.options()['soft'],so.spectrum(d,view)) if m=='fedtwincast' else Server(B,lr0))
   if m=='fedtwincast':
    init.append(8*32*33//2)
    original_prior=b.smooth_prior(np.full((24,400),10,'i4'))
    assert np.all(original_prior[1:]==original_prior[1])
    prior=np.concatenate([original_prior,np.repeat(original_prior[-1:],n-24,axis=0)])
    allrecv=np.ones((24,n,10),'i4')
    if self.newbank is None:self.newbank=view.calibration(bank,A,B,head)
    bank=self.newbank
    wire=Causal(bank,prior,allrecv)
    feedback=np.r_[payload(allrecv[:,:24]),np.full(n-24,24*41+40+30)]
  else:raise ValueError(m)
  initmax=float((check-original).abs().max())
  assert initmax<.0006 and torch.equal(check.argmax(1),original.argmax(1))
  ticks=[];valid=[];valpred=[];valcost=[];fitmetrics=[];testmetrics=[];testpred=[];testcost=[]
  sig=[];roll=[];delivery=[];otab=[];terminal=[];lrs=[];adapt=[];livemetrics=[]
  def collect(t,state):
   ta,tb,base=state
   v,p,loss=self.valid.evaluate(view,ta,tb,head,base)
   ticks.append(t);valid.append(v);valpred.append(p)
   if self.test:
    fitmetrics.append(self.fset.evaluate(view,ta,tb,head,base)[0])
    s0,t0,ce=self.hset.evaluate(view,ta,tb,head,base)
    testpred.append(t0);testmetrics.append(s0)
    if t==n:testcost.append(ce)
  if self.test:collect(0,(A,B,None))
  for t,(ix,items) in enumerate(zip(active,batches),1):
   lr=lr0*sched(t,'decay');lrs.append(lr)
   if m in ('right','fedtwincast'):
    if wire is None:server.opt.param_groups[0]['lr']=lr
    pt=gpu32(bank.decode(wire.state[0][ix])) if t>1 and wire else prev.repeat(8,1,1)
    u=view.local(A,head,pt,items)
    prev=server.push(lr,u,ix) if wire else server.push(u)
    sig.append(hasher(take(prev)))
    if wire:
     saved,work=wire.send(prev)
     assert np.all(work==work[0]) and np.all(saved==saved[0])
     assert wire.present[-1][2]==0 and wire.costs[-1]==8432
     current=gpu32(bank.decode(work[0]))
     cc=comm(init if t==1 else [],[server.code.amount]*8,[8432],int(feedback[t-1]),True)
    else:
     current=prev;cc=comm(init if t==1 else [],[SZ_B]*8,[SZ_B])
    state=(A,current,None);roll.append(cc);terminal.append(cc)
   else:
    if m in ('ffa','avg','flex','rot'):
     ai,bi=view.adam(d,head,items,a.repeat(8,1,1),b0.repeat(8,1,1),lr,flags=(int(m!='ffa'),1),base=pin)
     if m=='rot':ai,bi,pr=procrustes(ai,bi,a,b0,t)
     if m=='flex':
      alg._svd_id=f'{seed}_{idx}_{t}';a,b0,pr=flex_retract(ai,bi)
     elif m=='ffa':
      assert torch.equal(ai,a.expand_as(ai))
      b0=bi.mean(0)
     else:a,b0=ai.mean(0),bi.mean(0)
     state=(a,b0,pin);unit=SZ_B if m=='ffa' else SZ_AB
     up=[unit]*8;down=[unit];sig.append(hashfields(take(a),take(b0)))
    elif m=='fedsb':
     rr=view.adam(d,head,items,a.repeat(8,1,1),b0.repeat(8,1,1),lr,base=pin,R=middle)
     middle=rr.mean(0)
     state=(a,middle@b0,pin);up=[SZ_R]*8;down=[SZ_R];sig.append(hasher(take(middle)))
    elif m=='fedex':
     ai,bi=view.adam(d,head,items,a.repeat(8,1,1),b0.repeat(8,1,1),lr,base=(residual,))
     a=ai.mean(0);b0=bi.mean(0);merged=(ai@bi).mean(0)
     residual=residual+(merged-a@b0)
     state=(a,b0,(residual,));up=[SZ_AB]*8;down=[SZ_AB*8]
     sig.append(hashfields(take(a),take(b0),take(residual)))
    elif m=='fedotab':
     flags=(1,1) if t==1 else ((1,0) if t%2==0 else (0,1))
     ai,bi=view.adam(d,head,items,La[ix],Lb[ix],lr*(10 if flags==(1,0) else 1),flags)
     if flags[0]==0:assert torch.equal(ai,La[ix])
     if flags[1]==0:assert torch.equal(bi,Lb[ix])
     La[ix]=ai;Lb[ix]=bi
     G=(ai@bi).mean(0);up=[flags[0]*SZ_A+flags[1]*SZ_B]*8
     sig.append(hasher(take(G)))
     state=(A,torch.zeros_like(B),(G,))
     # Stopping at any plotted round would deliver a full aggregate. Continue via individual fits.
     if t<n:
      La,Lb,count,error=individual_otab(La,Lb,G);otab.append([count,24-count,error])
      down=[SZ_A]*count+[SZ_B]*(24-count)
     else:down=[8*SZ_AB]
    else:raise ValueError(m)
    outgoing=init if t==1 else []
    roll.append(comm(outgoing,up,down))
    terminal.append(comm(outgoing,up,[8*SZ_AB]) if m=='fedotab' else roll[-1])
   if (self.test and bins(t)) or (t>=336 and t%6==0):collect(t,state)
   if t%60==0 and m=='fedtwincast':
    print('PHASE',TASK,m,seed,idx,t,round(time.perf_counter()-tbegin,1),flush=True)
  valid=np.array(valid);valpred=np.array(valpred)
  cc=np.asarray(roll);ee=np.asarray(terminal)
  cost=np.vstack([np.zeros(9,dtype=np.int64),cc[:-1]]).cumsum(0)+ee
  assert np.all(cost[:,4:8].sum(1)==cost[:,8]) and np.all(np.diff(cost[:,8])>0)
  out=dict(fp_events=np.asarray(fp_events,dtype='f8').reshape(-1,9),ticks=ticks,valid=valid,vpred=valpred.astype('uint8'),vy=self.valid.y.astype('uint8'),server=sig,
      cont=cc,final=ee,cost=cost,rates=lrs,roster=roster,owner=owner,active=active,batches=batches.astype('i4'),
      task=TASK,method=alias,seed=seed,idx=idx,size=SZ,mode=mode,lr0=lr0,initmax=initmax)
  if m=='fedtwincast':
   out.update(effects=np.asarray(wire.present),wire=wire.hashes)
  if m=='fedotab':out.update(fits=np.array(otab),individual=livemetrics)
  assert np.isfinite(valid).all() and len(valid)==(66 if self.test else 5)
  out['dcheck']=self.diffs;out['readout']=view.fitref
  if m=='fedsb':out['basis_ratio']=ratio;out['basis_sha']=hashfields(take(a),take(b0))
  if m=='fedtwincast':out['sensitivity']=bank.weight
  out['roster']=roster
  if m=='fedtwincast':
   assert len(server.comm)==360 and server.code.amount==2560
   out.update(uplink=server.comm,energy=server.metrics)
  out.update(train=fitmetrics,test=testmetrics,tpred=np.array(testpred,dtype='u1'),ty=self.hset.y.astype('u1'),tce=testcost[0],
   assignment=self.group,frequency=self.freq,shards=self.shards)
  mid=dest.with_suffix('.stage')
  with mid.open('wb') as f:np.savez_compressed(f,**out)
  mid.replace(dest)
  stamp(dest.with_suffix('.json'),dict(size=SZ,task=TASK,seed=seed,method=alias,idx=idx,rate=lr0,roster=roster,
    sha=sha(dest),codes=sources(),assignment=self.group,plan=protocol,seconds=time.perf_counter()-tbegin,rounds=n,confirm=sha(expath)))
  print('ASSIGNMENT',SZ,TASK,self.group,seed,alias,round(time.perf_counter()-tbegin,2),flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser()
 a.add_argument('--seeds',type=int,nargs='+',choices=SEEDS,default=SEEDS)
 a.add_argument('--methods',nargs='+',choices=order,default=order)
 a.add_argument('--scenarios',nargs='+',choices=alphas,default=list(alphas))
 a=a.parse_args()
 d=None
 for group in a.scenarios:
  for seed in a.seeds:
   u=None
   for name in a.methods:
    p=file(group,seed,name)
    p.parent.mkdir(exist_ok=True,parents=True)
    with p.with_suffix('.lock').open('a')as fd:
     try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
     except BlockingIOError:continue
     if ok(p,seed,group,name):continue
     if d is None:d=Last(float(os.getenv('FRACTION','.135')))
     if u is None:u=Reallocation(d,seed,group)
     u.rerun(name)
   del u
 print('END_ALLOCATION',SZ,TASK,flush=True)
