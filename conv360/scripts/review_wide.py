"""Controlled seven-rate sensitivity for the post-review comparison.
Validation-only jobs never load held-out query descriptors or score test rows.
Per-task lock files name every extra held-out job, never an unrestricted test scan.
"""
from viewtrain import *
import shapeopt as so
from types import SimpleNamespace
import argparse,fcntl,gc,resource,platform
clock=time.perf_counter
barrier=torch.cuda.synchronize
plan=S/'review_plan.json'
study=json.loads(plan.read_text())
self_id=sha(Path(__file__))
assert sha(plan).startswith("d2e640bf8220") and SEEDS==study['seeds']
choices=DIR/'shared_range'/SZ/TASK/'selection.json'
selection=json.loads(choices.read_text())
orders=study['methods']
eplan=S/'review_wide_plan.json'
eq=json.loads(eplan.read_text())
assert eq['multipliers']==[1,.5,2,.25,4,.125,8] and eq['ticks']==[336,342,348,354,360]
permit=None
def selected(m):
 if m=='shaped':return .004 if (SZ,TASK)==('q30','banking') else .012
 if m=='low':m='fedtwincast'
 return selection['rates'][m][selection['choice'][m]]
def addr(mode,sd,h,m,lr):
 return Path('/dev/shm/ftc-review-r1')/mode/SZ/TASK/h/(f'{sd}_{m}_{int(round(lr*1000000))}.npz')
def ready(dst):
 p=dst.with_suffix('.json')
 if p.is_file():
  meta=json.loads(p.read_text())
  assert meta['secondary']==sha(eplan) and meta['sha']==sha(dst) and meta['plan']==sha(plan) and meta['selection']==sha(choices) and meta['rounds']==360
  return True
 return False
# Supplementary standard-head runs: an all-zero 64-vector must decode to zero.
# If an intermediate scale is zero, every possible final scale must round to zero in fp16.
# |sum(q_j f_j)| / sum(q_j^2) <= max|f_j| because each q_j is a nonzero odd integer.
# Recheck this for the exact affected group indices after quantization.
zero_audit=[];subnormal_audit=[]
@torch.no_grad()
def defined_zero(self,y):
 assert y.shape==(8,32,self.k)
 f=y.reshape(8,-1,self.g)
 if self.bits==1:
  code=f>=0;scale=f.abs().mean(-1)
 else:
  rms=(f*f).mean(-1,keepdim=True).sqrt()
  unit=(rms*(.5 if self.bits==2 else .167)).clamp_min(2.**-24)
  affected=None
  for j in range(3):
   no_signal=(unit==0)
   if bool(no_signal.any()):
    assert torch.isfinite(f).all()
    x=f[no_signal.squeeze(-1)]
    high=float(x.abs().max())
    if high>0:
     if high>=2.**-25 or not subnormal_audit:print("UNDERFLOW_CHECK",key,turn,j,high,flush=True)
     assert high<2.**-25
     subnormal_audit.append([turn,j,int((x!=0).any(-1).sum()),high])
    affected=no_signal if affected is None else (affected|no_signal)
    if j==1:
     amount=int(no_signal.sum())
     if not zero_audit:print("ZERO SCALE",key,turn,amount,flush=True)
     zero_audit.append([turn,amount])
    denom=torch.where(no_signal,1.,unit)
   else:denom=unit
   code=torch.round(.5*(f/denom+self.level)).clamp_(0,self.level)
   q=code*2.-self.level
   unit=((q*f).sum(-1,keepdim=True)/q.square().sum(-1,keepdim=True)).clamp_min(0.)
  if affected is not None:assert not unit[affected].to(torch.float16).ne(0).any()
  scale=unit.squeeze(-1)
 s=scale.contiguous().half().view(torch.uint8)
 c=code.to(torch.int32).reshape(8,-1,self.step)
 v=((c<<self.shifts).sum(-1)).to(torch.uint8)
 msg=torch.cat([v,s],1).contiguous()
 assert msg.shape==(8,self.amount)
 assert torch.isfinite(scale).all()
 return msg

class Plain(Joint):
 def logits(self,d,c,a,bt,head,base=None):
  return logits(d,c,a,bt,head,base)
class Check:
 def __init__(self,d,sd,h,evaluate):
  self.d=d;self.seed=sd;self.head=h;self.test=evaluate
  self.view=Joint(d,sd,Branch(*PARS['branch']),self.test) if h=='multi' else Plain(d,sd,Branch(1.,0.),self.test)
  if h=='single':self.view.cost=0
  self.config=prep_long(d,sd,360)
  bank,A,B,head,(owner,active,batches)=self.config
  self.roster=hashfields(owner,active,batches)
  self.valid=Record(d,2,True)
  if self.test:self.fset=Record(d,1,True);self.hset=Record(d,3,True)
  # Common warm-up and a functional test of the chosen form of the readout.
  self.diffs=self.view.demo(A,B,head)
  self.newbank=None;self.sub=None
  self.valid.evaluate(self.view,A,B,head,None)
  barrier()
 def run(self,mode,alias,lr0,dest):
  global turn,key
  zero_audit.clear();subnormal_audit.clear();key=(SZ,TASK,mode,self.head,self.seed,alias,lr0)
  n=360;seed=self.seed;framed=alias in ('low','shaped')
  m='fedtwincast' if framed else alias
  idx=int(round(lr0*1000000))
  d=self.d;view=self.view;fp_events.clear()
  bank,A,B,head,(owner,active,batches)=self.config
  roster=self.roster;self.newbank=None;self.sub=None
  gc.collect();barrier()
  torch.cuda.reset_peak_memory_stats();tbegin=clock()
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
   if framed:
    desc=so.spectrum(d,SimpleNamespace(dev={'phi':view.dev['phi']})) if alias=='shaped' else (None,None)
    server=so.Shaped(B,lr0,so.Spectral(4,2,1.),so.options()['soft' if alias=='shaped' else 'ce'],desc)
    server.code.low.encode=defined_zero.__get__(server.code.low)
   else:server=Server(B,lr0)
   if m=='fedtwincast':
    init.append(8*32*33//2)
    original_prior=b.smooth_prior(np.full((24,400),10,'i4'))
    assert np.all(original_prior[1:]==original_prior[1])
    prior=np.concatenate([original_prior,np.repeat(original_prior[-1:],n-24,axis=0)])
    allrecv=np.ones((24,n,10),'i4')
    if self.newbank is None:self.newbank=view.calibration(bank,A,B,head) if self.head=="multi" else bank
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
  barrier();setup=clock()-tbegin
  if self.test:collect(0,(A,B,None))
  barrier();es=[clock()-tbegin];us=[]
  for t,(ix,items) in enumerate(zip(active,batches),1):
   turn=t
   barrier();start=clock()
   lr=lr0*sched(t,'decay');lrs.append(lr)
   if m in ('right','fedtwincast'):
    if not framed:server.opt.param_groups[0]['lr']=lr
    pt=gpu32(bank.decode(wire.state[0][ix])) if t>1 and wire else prev.repeat(8,1,1)
    u=view.local(A,head,pt,items)
    prev=server.push(lr,u,ix) if framed else server.push(u)
    sig.append(hasher(take(prev)))
    if wire:
     saved,work=wire.send(prev)
     assert np.all(work==work[0]) and np.all(saved==saved[0])
     assert wire.present[-1][2]==0 and wire.costs[-1]==8432
     current=gpu32(bank.decode(work[0]))
     cc=comm(init if t==1 else [],[server.code.amount if framed else SZ_B]*8,[8432],int(feedback[t-1]),True)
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
   barrier();us.append(clock()-start)
   if (self.test and bins(t)) or (t>=336 and t%6==0):
    collect(t,state);barrier();es.append(clock()-tbegin)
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
  if self.test:out.update(train=fitmetrics,test=testmetrics,tpred=np.array(testpred,dtype='u1'),ty=self.hset.y.astype('u1'),tce=testcost[0],
             readout=view.fitref,head=self.head,us=np.array(us),es=np.array(es),setup=setup,begin_epoch=time.time()-es[-1])
  else:
   assert ticks==eq['ticks'] and not testpred
   out.update(readout=view.fitref,head=self.head,us=np.array(us),es=np.array(es),setup=setup)
   out.pop('owner');out.pop('active');out.pop('batches')
  if m=='fedtwincast':out['sensitivity']=bank.weight
  if framed:
   assert len(server.comm)==360 and server.code.amount==2560
   out['small_groups']=np.asarray(subnormal_audit,dtype='f8').reshape(-1,4)
   out['zero_groups']=np.asarray(zero_audit,dtype='i8').reshape(-1,2)
   out.update(uplink=server.comm,energy=server.metrics)
  assert len(es)==(66 if self.test else 6) and len(us)==360 and np.min(us)>0 and np.all(np.diff(es)>0) and sum(us)<=es[-1]-setup
  peak=torch.cuda.max_memory_allocated();cache=torch.cuda.max_memory_reserved()
  mid=dest.with_suffix('.stage')
  with mid.open('wb') as f:np.savez_compressed(f,**out)
  mid.replace(dest)
  stamp(dest.with_suffix('.json'),dict(size=SZ,task=TASK,seed=seed,method=alias,head=self.head,rate=lr0,roster=roster,
    sha=sha(dest),codes={**book(),**{q:sha(S/q) for q in ('rankpush.py','shapeopt.py')},Path(__file__).name:self_id},
    plan=sha(plan),secondary=sha(eplan),permit=sha(permit) if self.test else None,seconds=es[-1],training=sum(us),rounds=n,selection=sha(choices),mode=mode,
    device=torch.cuda.get_device_name(0),host=platform.node(),torch=str(torch.__version__),cuda=torch.version.cuda,
    peak=peak,reserved=cache,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
  print('CROSS',SZ,TASK,mode,self.head,seed,alias,lr0,round(sum(us),2),round(es[-1],2),flush=True)
def jobs(mode,sd,h):
 methods=np.random.default_rng(sd+study['tasks'].index(TASK)*18+study['size'].index(SZ)*184).permutation(orders).tolist()
 for m in methods:
  a=selected(m);b=study['fixed'][m]
  rates=[b*x for x in eq['multipliers']]
  if h=='multi' and m in orders[:8]:have_validation=set(rates)
  else:have_validation={a,b,*rates[:3]}
  if (SZ,TASK)==('q30','massive') and m in ('fedtwincast','right'):have_validation.update(rates[:3])
  if mode=='widev':
   for lr in rates:
    if lr not in have_validation:yield m,lr
  else:
   rec=locked_eq['rates'][h][m]
   assert rec['choice'] in range(7) and rec['lr']==rates[rec['choice']]
   if rec['extra']:yield m,rec['lr']
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('mode',choices=('widev','wideh'))
 p.add_argument('--seeds',nargs='+',type=int,default=study['seeds'])
 p.add_argument('--methods',nargs='+',default=orders)
 p.add_argument('--heads',nargs='+',default=study['heads'])
 a=p.parse_args()
 if a.mode=='wideh':
  permit=S/f'wide_lock_{SZ}_{TASK}.json'
  locked_eq=json.loads(permit.read_text())
  assert locked_eq['protocol']==sha(eplan) and locked_eq['source']==self_id and locked_eq['pair']==[SZ,TASK]
 assert set(a.seeds)<=set(SEEDS) and set(a.methods)<=set(orders) and set(a.heads)<=set(study['heads'])
 d=None
 for sd in a.seeds:
  for head in a.heads:
   u=None
   for name,lr in jobs(a.mode,sd,head):
    if name not in a.methods:continue
    out=addr(a.mode,sd,head,name,lr)
    out.parent.mkdir(exist_ok=True,parents=True)
    if ready(out):continue
    with out.with_suffix('.lock').open('a')as fd:
     try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
     except BlockingIOError:continue
     if ready(out):continue
     if d is None:d=Last(float(os.getenv('FRACTION','.145')))
     if u is None:u=Check(d,sd,head,a.mode=='wideh')
     u.run(a.mode,name,lr,out)
   del u;gc.collect()
 print('END_REVIEW',SZ,TASK,a.mode,a.seeds,flush=True)
