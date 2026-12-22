"""Independent training-seed check. Entry points are guard_train.py prepare/train.
Uses the same reliable protocol as fresh.py. See GUARDED.txt for comparisons.
"""
from viewtrain import *
import argparse,fcntl,math
import shapeopt as so
import mview as mv
import broadcast as aerial
import intent_train as warm
import sensitivity as sense
import gc
SEEDSET=tuple(range(62201,62207))
group='guarded'
root=DIR/'guard_seeds'/SZ/TASK
expath=DIR/'shared_range'/SZ/TASK/'selection.json'
import orientation as orient
from types import SimpleNamespace
protocol=sha(S/'GUARDED.txt')
gates=json.loads((S/'guard_choice.json').read_text())
winner=gates['selected']
assert gates['advance'] and winner in orient.TRIALS and gates['protocol']==protocol
assert gates['orientation']==sha(S/'orientation.py')and gates['plan']==sha(S/'ORIENT.txt')
assert gates['source']==sha(S/'pick_orientation.json') and json.loads((S/'pick_orientation.json').read_text())['selected']==winner
pieces={'shaped':orient.prior_key(),'matched':'T0'+winner[-1],'shifted':winner}
def intervention(d,seed,B,key):
 # Reload only the initialization/training/validation view. Never pass the
 # full held-out tensors to this optimizer. No peer-specific covariance.
 src=SimpleNamespace(held=False,dev=mv.read(seed,False))
 axes=[key[0]]+(['L']if key[1]=='1'else [])
 matrices={a:orient.operator(d,src,a)for a in axes}
 return orient.Oriented(B,key,matrices)
order=['avg','right','ffa','flex','rot','fedex','fedotab','fedsb','shaped','matched','shifted']
assert not set(SEEDS).intersection(SEEDSET) and set(aerial.NS)==set(SEEDS)
# Configure the in-process bank for the new cohort; do not edit any experiment input.
aerial.NS=SEEDSET
def sources():
 return {**book(),**{k:sha(S/k) for k in ('uplink.py','rankpush.py','shapeopt.py','guard_train.py','orientation.py','guard_choice.json','ORIENT.txt','pick_orientation.json')}}
def file(group,seed,m):return root/group/(m+'_'+str(seed)+'.npz')
def start(n):return root/'setup'/(str(n)+'.json')
def ready(n):
 assert n in SEEDSET
 r=json.loads(start(n).read_text())
 assert r['plan']==protocol and r['selection']==sha(expath) and r['primary']==sha(sealed())
 assert (r['seed'],r['size'],r['task'])==(n,SZ,TASK) and r['code']==sources()
 assert sha(mv.cmeta(n))==r['dev'] and sha(mv.cmeta(n,True))==r['test']
 for k,h in r['files'].items():
  assert sha(warm.O/k)==h
def prepare(n):
 assert n in SEEDSET
 assert json.loads(expath.read_text())['primary']==sha(sealed())
 assert mv.checklock()==sha(sealed()) and json.loads(sealed().read_text())['codes']==book()
 assert warm.O==aerial.O and warm.O.name==TASK
 assert warm.O.parent.name==('large' if SZ=='q30' else 'tasks')
 files=[warm.O/f'source_{n}.npz',warm.O/f'intent_a_{n}.npz',warm.O/f'sens_intent_{n}.npz']
 assert not (warm.O/f'train_{n}.json').exists()
 t=time.monotonic()
 if not all(x.is_file() for x in files):
  d=Last(.17)
  if not files[0].exists():warm.pathsave(files[0],**warm.start_model(d,n))
  if not files[1].exists():warm.pathsave(files[1],**warm.adapt(d,n,warm.load(files[0]),.004))
  if not files[2].exists():sense.attention(d,warm.load(files[1]),n)
  del d
  gc.collect();torch.cuda.empty_cache()
 init=warm.load(files[0]);tr=warm.load(files[1]);state=warm.load(files[2])
 assert int(tr['seed'])==n and tr['B'].shape==(25,32,2048) and np.isfinite(tr['B']).all()
 assert np.array_equal(tr['B'][0],init['B']) and np.array_equal(tr['A'],init['A'])
 assert np.min(np.trace(state['rowgram'],axis1=1,axis2=2))>0
 print('INIT',SZ,TASK,n,round(time.monotonic()-t,2),flush=True)
 for held in [False,True]:
  if not mv.cpath(n,held).exists():mv.make(n,held)
  mv.read(n,held)
  gc.collect();torch.cuda.empty_cache()
 audit=dict(plan=protocol,selection=sha(expath),primary=sha(sealed()),seed=n,size=SZ,task=TASK,code=sources(),
   inputs=sha(warm.O/'intent.npz'),dev=sha(mv.cmeta(n)),test=sha(mv.cmeta(n,True)),
   files={z.name:sha(z)for z in files},modules={k.__name__:sha(Path(k.__file__))for k in [warm,sense,aerial]})
 if not start(n).is_file():stamp(start(n),audit)
 assert json.loads(start(n).read_text())==audit
 ready(n)
 print('MATERIALIZED',SZ,TASK,n,round(time.monotonic()-t,2),torch.cuda.max_memory_reserved()//2**20,flush=True)
def ok(p,sd,group,m):
 if not p.with_suffix('.json').exists():return False
 q=json.loads(p.with_suffix('.json').read_text())
 assert q['sha']==sha(p) and q['plan']==protocol and q['codes']==sources() and q['confirm']==sha(expath)
 assert q['seed']==sd and q['size']==SZ and q['task']==TASK and q['method']==m and q['assignment']==group
 assert q['preparation']==sha(start(sd))
 return True
class Refresh(Paired):
 def rerun(self,alias):
  n=360;mode='held';seed=self.seed
  m='fedtwincast' if alias in pieces else alias
  dest=file(self.group,seed,alias)
  d=self.d;view=self.view;fp_events.clear();tbegin=time.perf_counter()
  bank,A,B,head,(owner,active,batches)=self.config
  roster=self.roster
  if alias in pieces:
   idx=int(pieces[alias][2]);lr0=orient.amounts(pieces[alias])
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
   server=(intervention(d,seed,B,pieces[alias]) if m=='fedtwincast' else Server(B,lr0))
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
   out.update(uplink=server.comm,energy=server.metrics,operator=pieces[alias])
  out.update(train=fitmetrics,test=testmetrics,tpred=np.array(testpred,dtype='u1'),ty=self.hset.y.astype('u1'),tce=testcost[0],
   assignment=self.group,frequency=self.freq,shards=self.shards)
  mid=dest.with_suffix('.stage')
  with mid.open('wb') as f:np.savez_compressed(f,**out)
  mid.replace(dest)
  stamp(dest.with_suffix('.json'),dict(size=SZ,task=TASK,seed=seed,method=alias,idx=idx,rate=lr0,roster=roster,
    sha=sha(dest),codes=sources(),assignment=self.group,preparation=sha(start(seed)),plan=protocol,seconds=time.perf_counter()-tbegin,rounds=n,confirm=sha(expath)))
  print('GUARDED',SZ,TASK,self.group,seed,alias,round(time.perf_counter()-tbegin,2),flush=True)
class Replication(Refresh):
 def __init__(self,d,seed):
  ready(seed)
  self.d=d;self.test=True;self.mode='held';self.seed=seed
  self.frozen=json.loads(sealed().read_text())
  assert self.frozen['codes']==book() and self.frozen['scope']=='held'
  self.view=view=Joint(d,seed,Branch(*PARS['branch']),True)
  self.config=prep_long(d,seed,360)
  bank,A,B,head,(owner,active,batches)=self.config
  self.fset=Record(d,1,True);self.hset=Record(d,3,True);self.valid=Record(d,2,True)
  self.diffs=view.demo(A,B,head)
  self.newbank=None;self.sub=None
  self.roster=hashfields(owner,active,batches)
  # Independently replay the full roster and minibatch stream before any learner runs.
  players=np.random.default_rng(88491+seed)
  assert np.array_equal(owner,players.permutation(64)%24)
  assert np.array_equal(np.sort(active.reshape(120,24),axis=1),np.broadcast_to(np.arange(24),(120,24)))
  assert np.all(d.meta[batches,1]==1)
  assert np.all(owner[d.clients[batches]]==active[:,None,:,None])
  assert np.all(np.diff(np.sort(batches,axis=-1),axis=-1)>0)
  self.group=group
  self.extra=json.loads(expath.read_text())
  assert self.extra['primary']==sha(sealed())
  self.schedule=self.config[-1]
  owner,active,batches=self.schedule
  assert self.roster==hashfields(owner,active,batches)
  self.shards=np.where(d.meta[:,1]==1,d.clients,-1)
  samples=[np.flatnonzero((d.meta[:,1]==1)&np.isin(self.shards,np.flatnonzero(owner==i)))for i in range(24)]
  k=int(d.meta[:,3].max())+1
  self.freq=np.stack([np.bincount(d.meta[x,3],minlength=k) for x in samples])
  assert self.freq.sum()==(d.meta[:,1]==1).sum() and self.freq.sum(1).min()>=8
  path=root/'schedules'/(str(seed)+'.json')
  path.parent.mkdir(parents=True,exist_ok=True)
  info=dict(model=SZ,task=TASK,seed=seed,assignment=group,setup=sha(start(seed)),plan=protocol,
            training=sha(Path(__file__)),roster=self.roster,selection=sha(expath),bytes=self.view.cost)
  with path.with_suffix('.lock').open('a') as fd:
   fcntl.flock(fd,fcntl.LOCK_EX)
   if not path.exists():stamp(path,info)
   assert json.loads(path.read_text())==info
if __name__=='__main__':
 a=argparse.ArgumentParser()
 a.add_argument('stage',choices=['prepare','train'])
 a.add_argument('--seeds',type=int,nargs='+',choices=SEEDSET,default=SEEDSET)
 a.add_argument('--methods',nargs='+',choices=order,default=order)
 a=a.parse_args()
 assert __debug__
 d=None
 for seed in a.seeds:
  if a.stage=='prepare':
   p=start(seed);p.parent.mkdir(exist_ok=True,parents=True)
   with p.with_suffix('.lock').open('a')as fd:
    try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:continue
    prepare(seed)
   continue
  assert start(seed).is_file(),(SZ,TASK,seed)
  u=None
  for name in a.methods:
   p=file(group,seed,name)
   p.parent.mkdir(exist_ok=True,parents=True)
   with p.with_suffix('.lock').open('a')as fd:
    try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:continue
    if ok(p,seed,group,name):continue
    if d is None:d=Last(.14)
    if u is None:u=Replication(d,seed)
    u.rerun(name)
  del u
 print('GUARDED_END',SZ,TASK,a.stage,flush=True)
