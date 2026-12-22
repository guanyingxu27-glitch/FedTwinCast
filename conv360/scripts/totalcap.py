"""Budget at 360 uploads by the frozen rank-four protocol, including initialization,
headers, final delivery, client messages and feedback. No sampling of future packets.
Use the matched validation-only run to reproduce the exact last feasible prefix
of each of the seven training schedules. Then lock one rate per algorithm.
"""
from viewtrain import *
import argparse
POOL=DIR/'totalcap'/SZ/TASK
def pad(n):return n+56*((n+1343)//1344)
def capvalue(job):
 rate=jsrate()
 assert rate==2560
 head=job.config[3]
 return sum(map(pad,[sizebase(head),job.view.cost,8*32*33//2]))+360*(8432+8*pad(rate))+12*1031+348*1054
def jsrate():
 z=json.loads((DIR/'rank_choice.json').read_text())
 assert z['scheme']=={'k':4,'bits':2,'residual':1.0}
 return z['bytes']
def codeinfo():
 return {**book(),'totalcap.py':sha(Path(__file__)),'rank_choice.json':sha(DIR/'rank_choice.json')}
def capfile(mode,m,sd,k):return POOL/mode/(m+'_'+str(sd)+'_'+str(k)+'.npz')
def verified(p):
 rec=p.with_suffix('.json')
 if not rec.exists():return False
 q=json.loads(rec.read_text());assert q['sha']==sha(p) and q['codes']==codeinfo()
 return True
def seal(m):
 refs={};v=[];budget=set();step=set()
 assert sealed().is_file()
 f=json.loads(sealed().read_text())
 assert f['scope']=='held' and f['codes']==book()
 for k in range(7):
  hits=0
  for sd in SEEDS:
   p=capfile('val',m,sd,k);assert verified(p)
   w=loadz(p)
   assert 'test' not in w and 'ty' not in w and 'tpred' not in w
   src=pth('val',sd,m,k);assert w['reference']==f['files'][src.name]
   refs[p.name]=sha(p);hits+=int(np.sum(w['vpred']==w['vy']))
   budget.add(int(w['cap']));step.add(int(w['stop']))
  v.append(hits)
 assert len(refs)==42 and len(budget)==len(step)==1
 out=dict(task=TASK,size=SZ,method=m,choice=int(np.argmax(v)),correct=v,steps=step.pop(),
     cap=budget.pop(),refs=refs,sources=codeinfo(),full=sha(sealed()))
 p=POOL/'choice'/(m+'.json')
 if not p.exists():
  p.parent.mkdir(exist_ok=True,parents=True);stamp(p,out)
 else:assert json.loads(p.read_text())==out
 print('BUDGET_LOCK',SZ,TASK,m,out['choice'],out['steps'],out['cap'],v,flush=True)
 return out['choice']
class Check(Paired):
 def assess(self,m,idx):
  n=360;mode=self.mode;seed=self.seed
  dest=capfile(mode,m,seed,idx)
  if verified(dest):return
  rf=pth('val',seed,m,idx)
  assert done(rf),rf
  match_run=loadz(rf)
  budget=capvalue(self)
  stop=int(np.count_nonzero(match_run['cost'][:,8]<=budget))
  assert 1<=stop<360 and int(match_run['cost'][stop-1,8])<=budget<int(match_run['cost'][stop,8])
  if self.test:
   choice=POOL/'choice'/(m+'.json')
   w=json.loads(choice.read_text())
   assert w['choice']==idx and w['full']==sha(sealed())
   old=capfile('val',m,seed,idx);assert w['refs'][old.name]==sha(old)
  d=self.d;view=self.view;fp_events.clear();tbegin=time.perf_counter()
  bank,A,B,head,(owner,active,batches)=self.config
  roster=self.roster;lr0=grid(mode)[m][idx]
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
   server=Server(B,lr0);prev=B;wire=None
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
  assert match_run['roster']==roster and match_run['readout']==view.fitref
  sig=[];lrs=[];roll=[];terminal=[];otab=[]
  for t,(ix,items) in enumerate(zip(active,batches),1):
   lr=lr0*sched(t,'decay');lrs.append(lr)
   if m in ('right','fedtwincast'):
    server.opt.param_groups[0]['lr']=lr
    pt=gpu32(bank.decode(wire.state[0][ix])) if t>1 and wire else prev.repeat(8,1,1)
    u=view.local(A,head,pt,items)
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
   if t>=stop:break
  assert np.array_equal(match_run['server'][:stop],sig) and np.array_equal(match_run['rates'][:stop],lrs)
  assert np.array_equal(match_run['cont'][:stop],roll) and np.array_equal(match_run['final'][:stop],terminal)
  if m=='fedtwincast':assert np.array_equal(match_run['wire'][:stop],wire.hashes)
  a0,b1,b2=state
  v,o,c=self.valid.evaluate(view,a0,b1,head,b2)
  data=dict(stop=stop,cap=budget,cost=match_run['cost'][stop-1],next_cost=match_run['cost'][stop],size=SZ,task=TASK,method=m,
     idx=idx,seed=seed,rate=lr0,server=sig,reference=sha(rf),roster=roster,readout=view.fitref,
     vy=self.valid.y.astype('u1'),valid=v,vpred=o.astype('u1'),vce=c)
  if self.test:
   prev=loadz(old)
   assert set(prev)==set(data)
   for key in prev:assert np.array_equal(prev[key],data[key]),key
   a2,b3,c2=self.hset.evaluate(view,a0,b1,head,b2)
   data.update(ty=self.hset.y.astype('u1'),test=a2,tpred=b3.astype('u1'),tce=c2,lock=sha(choice))
  dest.parent.mkdir(exist_ok=True,parents=True)
  mid=dest.with_suffix('.stage')
  with mid.open('wb') as f:np.savez_compressed(f,**data)
  mid.replace(dest)
  stamp(dest.with_suffix('.json'),dict(method=m,size=SZ,task=TASK,phase=mode,seed=seed,idx=idx,
        sha=sha(dest),codes=codeinfo(),seconds=time.perf_counter()-tbegin))
  print('CAP',SZ,TASK,mode,m,seed,idx,stop,round(v[0]*100,3),budget,round(time.perf_counter()-tbegin,1),flush=True)
def go():
 p=argparse.ArgumentParser()
 p.add_argument('phase',choices=['val','seal','held'])
 p.add_argument('--methods',nargs='+',choices=METHODS,default=METHODS)
 p.add_argument('--seeds',type=int,nargs='+',choices=SEEDS,default=SEEDS)
 p.add_argument('--idx',type=int,nargs='+',choices=range(7),default=list(range(7)))
 p.add_argument('--early',action='store_true')
 args=p.parse_args()
 mode=args.phase
 assert not args.early or mode=='val'
 if mode=='seal':
  for m in args.methods:seal(m)
  return
 d=None;miss=0;held=mode=='held'
 for sd in args.seeds:
  job=None
  for m in args.methods:
   if held:
    k=json.loads((POOL/'choice'/(m+'.json')).read_text())['choice'];ks=[k]
   else:ks=args.idx
   lock=POOL/'locks'/(mode+'_'+m+'_'+str(sd)+'.lck')
   lock.parent.mkdir(exist_ok=True,parents=True)
   with lock.open('a') as l:
    try:fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:continue
    for k in ks:
     if verified(capfile(mode,m,sd,k)):continue
     if args.early and not pth('val',sd,m,k).with_suffix('.json').is_file():
      miss+=1;continue
     if d is None:d=Last(float(os.environ.get('FRACTION','.14')))
     if job is None:job=Check(mode,sd,d)
     job.assess(m,k)
  del job
 print('END_CAP',SZ,TASK,mode,'deferred',miss,flush=True)
if __name__=='__main__':go()
