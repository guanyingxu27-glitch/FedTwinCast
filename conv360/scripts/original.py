"""Long FL trajectories for the two Qwen adapters. All real training runs on the TMC cloud GPU.
Validation grid, independently locked confirmation tests and constant-rate controls.
Run under the working directory created by tools/stage.py.
"""
from pathlib import Path
import json,sys,os,datetime,hashlib,math,time,functools,traceback
R=Path('/root/tmc190');C=R/'conv360';S=C/'scripts';P=R/'repl24'
assert Path.cwd()==R and __debug__
SZ=os.environ['CSIZE'];TASK=os.environ['TMC_TASK']
protocol=json.loads((S/'protocol.json').read_text())
control=json.loads((S/'init24.json').read_text())[SZ][TASK]
BASE=P if SZ=='q15' else P/'large'
PP=(R/'src' if SZ=='q15' else P/'large_code')
assert SZ in protocol['models'] and TASK in protocol['tasks']
SEEDS=protocol['seeds'];METHODS=protocol['methods'];MUL=protocol['multipliers'];TOTAL=protocol['nominal']
def sha(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def stamp(path,out):
 path.parent.mkdir(parents=True,exist_ok=True)
 q=path.with_suffix(path.suffix+'.next')
 q.write_text(json.dumps(out,ensure_ascii=False,allow_nan=False,sort_keys=True)+'\n');q.replace(path)
def model_lock():
 return C/'locks'/(SZ+'_'+TASK+'.json')
def result(stage,seed,m,idx):
 return C/'runs'/SZ/TASK/stage/f'{m}_{seed}_{idx}.npz'
def bins(t):
 return t in (0,1) or (t<=24 and t%3==0) or t%6==0
def sched(t,mode):
 if mode=='flat' or t<=24:return 1.
 return .02+.98*(1.+math.cos(math.pi*min(1.,(t-24)/216.)))*.5
# Before importing torch, single-threaded host libraries limit contention.
import numpy as np
def check_file(p):
 if not p.with_suffix('.json').exists():return False
 z=json.loads(p.with_suffix('.json').read_text())
 assert z['sha']==sha(p) and z['protocol']==sha(S/'protocol.json') and z['task']==TASK and z['size']==SZ,p
 return True
def loadz(path):
 with np.load(path,allow_pickle=False) as f:return {k:f[k] for k in f.files}
def lock():
 roster={};picked={};scores={};hosts={}
 for m in METHODS:
  values=[]
  for opt in range(len(MUL)):
   val=[]
   for seed in SEEDS:
    file=result('select',seed,m,opt)
    assert check_file(file),file
    row=loadz(file)
    assert list(row['ticks'][-5:])==[336,342,348,354,360]
    assert row['valid'].shape==(len(row['ticks']),3) and np.isfinite(row['valid']).all()
    assert np.array_equal((row['vpred']==row['vy']).mean(1),row['valid'][:,0])
    assert len(row['server'])==TOTAL and row['idx']==opt and row['method']==m and int(row['seed'])==seed
    assert row['roster']==hosts.setdefault(seed,str(row['roster']))
    assert np.all(row['cost'][:,4:8].sum(1)==row['cost'][:,8])
    roster[file.name]=sha(file)
    val.append(row['valid'][-5:].mean(0))
   values.append(np.mean(val,axis=0).tolist())
  scores[m]=values;picked[m]=int(np.argmax(np.asarray(values)[:,0]))
 payload=dict(model=SZ,task=TASK,picks=picked,values=scores,files=roster,protocol=sha(S/'protocol.json'))
 assert len(roster)==378 and len(picked)==9
 out=model_lock()
 if out.exists():assert json.loads(out.read_text())==payload
 else:stamp(out,payload)
 print('LOCK',SZ,TASK,picked,sha(out),flush=True)
if __name__=='__main__' and sys.argv[1]=='lock':lock();sys.exit()
from federated import Held, torch, logits, confusion, F, take, prep, ROOT_REL, b, ALGS, SZ_A, SZ_B, SZ_AB, SZ_R, REF_RATES, hashfields, gpu32, Server, Causal, payload, train_local, adam_local, procrustes, flex_retract, individual_otab, sizebase, comm, hasher, Last
import federated as alg
import reliable as rel
import closed as loop
import last_block
import threadpoolctl
threadpoolctl.threadpool_limits(limits=1,user_api='blas')
torch.set_num_threads(1)
assert torch.cuda.is_available() and torch.are_deterministic_algorithms_enabled()
assert R==Path('/root/tmc190') and TASK==os.environ['TMC_TASK']
assert SZ==os.environ['CSIZE'] and set(METHODS)==set(ALGS)
assert str(ROOT_REL)==str(BASE/'retrain'/TASK)
assert str(b.__file__)==str(P/'serializer2'/'baseline.py')
assert last_block.__file__==str(PP/'last_block.py')
def prep_long(d,seed,n):
 bank,A,B,head,(owner,active,batches)=prep(d,seed)
 # Generate a sequence of 24-round blocks, continuing the same random state.
 # Matching old simultaneous participants requires sampling the 24 rounds in blocks.
 rng=np.random.default_rng(88491+seed)
 assert np.array_equal(owner,rng.permutation(64)%24)
 clients=[np.flatnonzero((d.meta[:,1]==1)&np.isin(d.clients,np.flatnonzero(owner==i))) for i in range(24)]
 teams=[];samples=[]
 for _ in range((n+23)//24):
  aa=np.stack([rng.permutation(24).reshape(3,8) for i in range(8)]).reshape(24,8)
  ss=np.array([[[rng.choice(clients[i],8,replace=False) for i in team] for j in range(2)] for team in aa])
  teams.append(aa);samples.append(ss)
 assert np.array_equal(teams[0],active) and np.array_equal(samples[0],batches)
 aa=np.concatenate(teams)[:n];ss=np.concatenate(samples)[:n]
 assert np.all(d.meta[ss,1]==1) and aa.shape==(n,8)
 assert np.all(np.sort(aa.reshape(-1,24),axis=1)==np.arange(24))
 return bank,A,B,head,(owner,aa,ss)
class Metrics(Held):
 @torch.no_grad()
 def results(self,a,b0,head,base=None):
  preds=[];losses=[]
  for c in self.ctxs:
   y=logits(self.d,c,a,b0,head,base)
   preds.append(y.argmax(1).view(24,-1))
   losses.append(F.cross_entropy(y,c['y'],reduction='none').view(24,-1))
  out=take(torch.cat(preds,1).flatten())[self.back].astype('i2')
  ce=take(torch.cat(losses,1).flatten())[self.back].astype('f8')
  assert np.all(np.isfinite(ce))
  return np.r_[confusion(self.y,out,self.k),float(ce.mean())],out,ce.astype('f')

class Trial:
 def __init__(self,mode):
  self.mode=mode
  self.locked=None
  if mode.startswith('confirm'):
   self.locked=json.loads(model_lock().read_text())
   assert self.locked['model']==SZ and self.locked['task']==TASK and self.locked['protocol']==sha(S/'protocol.json')
  self.d=Last(float(os.getenv('FRACTION','.143')))
  self.val=Metrics(self.d,2)
  self.measure=(mode.startswith('confirm') or mode.startswith('direct'))
  if self.measure:self.tst=Metrics(self.d,3);self.fit=Metrics(self.d,1)
 def run(self,seed,m,idx,n):
  mode=self.mode; dest=result(mode,seed,m,idx)
  if check_file(dest):
   assert len(loadz(dest)['server'])==n
   return
  tbegin=time.perf_counter()
  assert n>=24 and n%6==0
  carry=mode.startswith('direct')
  if carry:assert idx==control[m]['idx']
  if self.locked:
   assert self.locked['picks'][m]==idx
   tmp=result('select',seed,m,idx);assert sha(tmp)==self.locked['files'][tmp.name]
  d=self.d
  config=prep_long(d,seed,n);bank,A,B,head,(owner,active,batches)=config
  assert hashfields(owner,active[:360],batches[:360])==json.loads((S/'rosters.json').read_text())[SZ+'_'+TASK][str(seed)]
  assert hashfields(owner,active[:24],batches[:24])==control[m]['seeds'][str(seed)]['participation']
  roster=hashfields(owner,active,batches)
  lr0=REF_RATES[m]*MUL[idx]
  if idx==control[m]['idx']:assert lr0==control[m]['lr']
  init=[sizebase(head)];a=A;b0=B;pin=None
  anchor=d.context(np.flatnonzero(d.meta[:,1]==0)[:32])
  initmax=0.
  with torch.no_grad():original=logits(d,anchor,A,B,head)
  check=original
  if m=='ffa':
   pin=(A,B)
   a=gpu32(np.random.default_rng(202601+seed).uniform(-len(A)**-.5,len(A)**-.5,size=(len(A),32)))
   b0=torch.zeros_like(B);init.append(SZ_A)
   check=logits(d,anchor,a,b0,head,pin)
  elif m in ('avg','flex','rot'):
   check=logits(d,anchor,a,b0,head,pin)
  elif m=='fedsb':
   ROOT_REL.mkdir(exist_ok=True,parents=True)
   a,b0=alg.subspace(d,seed,config)
   middle=torch.zeros(32,32,device='cuda');pin=(A,B);init.append(SZ_AB)
   check=logits(d,anchor,a,middle@b0,head,pin)
  elif m=='fedex':
   residual=torch.zeros(len(A),2048,device='cuda')
   check=logits(d,anchor,A,B,head,(residual,))
  elif m=='fedotab':
   La=A.repeat(24,1,1);Lb=B.repeat(24,1,1)
   check=logits(d,anchor,La[0],Lb[0],head)
  elif m in ('right','fedtwincast'):
   server=Server(B,lr0);prev=B;wire=None
   if m=='fedtwincast':
    init.append(8*32*33//2)
    original_prior=b.smooth_prior(np.full((24,400),10,'i4'))
    assert np.all(original_prior[1:]==original_prior[1])
    prior=np.concatenate([original_prior,np.repeat(original_prior[-1:],n-24,axis=0)])
    allrecv=np.ones((24,n,10),'i4')
    wire=Causal(bank,prior,allrecv)
    feedback=np.r_[payload(allrecv[:,:24]),np.full(n-24,24*41+40+30)]
  else:raise ValueError(m)
  initmax=float((check-original).abs().max())
  assert initmax<5e-5 and torch.equal(check.argmax(1),original.argmax(1))
  ticks=[];valid=[];valpred=[];valcost=[];fitmetrics=[];testmetrics=[];testpred=[];testcost=[]
  sig=[];roll=[];delivery=[];otab=[];terminal=[];lrs=[];adapt=[];livemetrics=[]
  def collect(t,state):
   ta,tb,base=state
   v,p,loss=self.val.results(ta,tb,head,base)
   ticks.append(t);valid.append(v);valpred.append(p)
   if self.measure:
    tr,_,_=self.fit.results(ta,tb,head,base)
    z,y,loss2=self.tst.results(ta,tb,head,base)
    fitmetrics.append(tr);testmetrics.append(z);testpred.append(y);testcost.append(loss2);valcost.append(loss)
  collect(0,(A,B,None))
  for t,(ix,items) in enumerate(zip(active,batches),1):
   lr=lr0*sched(t,'flat' if carry else 'decay');lrs.append(lr)
   if m in ('right','fedtwincast'):
    server.opt.param_groups[0]['lr']=lr
    pt=gpu32(bank.decode(wire.state[0][ix])) if t>1 and wire else prev.repeat(8,1,1)
    u=train_local(d,A,head,pt,items)
    prev=server.push(u);sig.append(hasher(take(prev)))
    if wire:
     saved,work=wire.send(prev)
     assert np.all(work==work[0]) and np.all(saved==saved[0])
     assert wire.present[-1][2]==0 and wire.costs[-1]==8432
     current=gpu32(bank.decode(work[0]))
     cc=comm(init if t==1 else [],[SZ_B]*8,[8432],int(feedback[t-1]),True)
    else:
     current=prev;cc=comm(init if t==1 else [],[SZ_B]*8,[SZ_B])
    state=(A,current,None);roll.append(cc);terminal.append(cc)
   else:
    if m in ('ffa','avg','flex','rot'):
     ai,bi=adam_local(d,head,items,a.repeat(8,1,1),b0.repeat(8,1,1),lr,flags=(int(m!='ffa'),1),base=pin)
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
     rr=adam_local(d,head,items,a.repeat(8,1,1),b0.repeat(8,1,1),lr,base=pin,R=middle)
     middle=rr.mean(0)
     state=(a,middle@b0,pin);up=[SZ_R]*8;down=[SZ_R];sig.append(hasher(take(middle)))
    elif m=='fedex':
     ai,bi=adam_local(d,head,items,a.repeat(8,1,1),b0.repeat(8,1,1),lr,base=(residual,))
     a=ai.mean(0);b0=bi.mean(0);merged=(ai@bi).mean(0)
     residual=residual+(merged-a@b0)
     state=(a,b0,(residual,));up=[SZ_AB]*8;down=[SZ_AB*8]
     sig.append(hashfields(take(a),take(b0),take(residual)))
    elif m=='fedotab':
     flags=(1,1) if t==1 else ((1,0) if t%2==0 else (0,1))
     ai,bi=adam_local(d,head,items,La[ix],Lb[ix],lr*(10 if flags==(1,0) else 1),flags)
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
      if self.measure and bins(t):livemetrics.append([t,*self.val.results(La,Lb,head)[0]])
     else:down=[8*SZ_AB]
    else:raise ValueError(m)
    outgoing=init if t==1 else []
    roll.append(comm(outgoing,up,down))
    terminal.append(comm(outgoing,up,[8*SZ_AB]) if m=='fedotab' else roll[-1])
   if bins(t):collect(t,state)
   if t%60==0 and m=='fedtwincast':
    print('PHASE',TASK,m,seed,idx,t,round(time.perf_counter()-tbegin,1),flush=True)
  valid=np.array(valid);valpred=np.array(valpred)
  cc=np.asarray(roll);ee=np.asarray(terminal)
  cost=np.vstack([np.zeros(9,dtype=np.int64),cc[:-1]]).cumsum(0)+ee
  assert np.all(cost[:,4:8].sum(1)==cost[:,8]) and np.all(np.diff(cost[:,8])>0)
  out=dict(ticks=ticks,valid=valid,vpred=valpred.astype('uint8'),vy=self.val.y.astype('uint8'),server=sig,
      cont=cc,final=ee,cost=cost,rates=lrs,roster=roster,owner=owner,active=active,batches=batches.astype('i4'),
      task=TASK,method=m,seed=seed,idx=idx,size=SZ,mode=mode,lr0=lr0,initmax=initmax)
  if m=='fedtwincast':
   out.update(effects=np.asarray(wire.present),wire=wire.hashes)
  if m=='fedotab':out.update(fits=np.array(otab),individual=livemetrics)
  if self.measure:
   out.update(train=fitmetrics,test=testmetrics,tpred=np.array(testpred,dtype='uint8'),ty=self.tst.y.astype('uint8'),
      tce=testcost,vce=valcost)
  if self.locked:
   prior=loadz(result('select',seed,m,idx))
   for k in ('valid','vpred','vy','server','rates'):
    p=prior[k];z=np.asarray(out[k])[:len(p)]
    assert np.array_equal(p,z),('grid vs confirmation',k,seed,m,idx)
   assert np.array_equal(prior['cost'],cost[:TOTAL])
  dest.parent.mkdir(parents=True,exist_ok=True)
  mid=dest.with_suffix('.stage')
  with mid.open('wb') as f:np.savez_compressed(f,**out)
  mid.replace(dest)
  for key in ('server','ticks','valid'):
   with np.load(dest,allow_pickle=False) as z:assert np.array_equal(z[key],out[key])
  stamp(dest.with_suffix('.json'),dict(size=SZ,task=TASK,seed=seed,method=m,idx=idx,rate=lr0,roster=roster,
         sha=sha(dest),protocol=sha(S/'protocol.json'),code=sha(Path(__file__)),seconds=time.perf_counter()-tbegin,rounds=n,
         policy='constant' if carry else 'cosine',phase=mode,
         confirm_lock=sha(model_lock()) if self.locked else None,peak=torch.cuda.max_memory_allocated()))
  print('DONE',mode,SZ,TASK,seed,m,idx,n,round(time.perf_counter()-tbegin,1),flush=True)

if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser()
 parser.add_argument('mode')
 parser.add_argument('--n',type=int,default=TOTAL)
 parser.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
 parser.add_argument('--methods',nargs='+',default=METHODS)
 parser.add_argument('--opts',type=int,nargs='+',default=list(range(7)))
 args=parser.parse_args()
 mode=args.mode
 assert mode in ('select','direct','probe','confirm') or (mode.startswith(('confirm','direct')) and mode.endswith(str(args.n)))
 assert args.n>=TOTAL or mode=='probe'
 assert args.n==TOTAL or mode!='select'
 job=Trial(mode)
 print('JOB_READY',mode,SZ,TASK,time.time(),flush=True)
 failed=0
 for seed in args.seeds:
  for m in args.methods:
   opts=([control[m]['idx']] if mode.startswith('direct') else [job.locked['picks'][m]] if mode.startswith('confirm') else args.opts)
   for idx in opts:
    try:job.run(seed,m,idx,args.n)
    except Exception as e:
     print('FAILED',mode,SZ,TASK,m,seed,idx,str(e)[:350],flush=True)
     traceback.print_exc()
     failed+=1
     if failed>=2 or mode=='probe':raise
 if failed:raise RuntimeError(('failures',failed))
