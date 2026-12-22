"""Common effective-matrix readout and real online ten-packet adaptation.
Validation scans have no test rows. A single committed manifest controls the
confirmatory pass. Every training sample and active client is first matched
against the original full-duration protocol.
"""
from viewmodel import *
import iv,fcntl
import scipy.linalg
# Same factorization and rank; verify difficult tails by both LAPACK drivers, as for the larger model.
# Source flex3/federated.py SHA-256 99d33452505d67f81a428cce864d95c29ee2c92a465ae10b05d4e3d8924f1a23
fp_events=[]
def flex_retract(ai,bi):
 # W=mean(A_i B_i). Reduce its SVD to a 256x256 core. Each client
 # contributes the same number of training examples. s=1, rank=32.
 mat=take(ai).astype('f8').transpose(1,0,2).reshape(ai.shape[1],256)
 bat=take(bi).astype('f8').reshape(256,2048).T
 q,r=scipy.linalg.qr(mat,mode='economic',check_finite=True)
 z,u=scipy.linalg.qr(bat,mode='economic',check_finite=True)
 core=r@u.T/len(ai)
 left,s,right=scipy.linalg.svd(core,full_matrices=False,lapack_driver='gesdd')
 out=q@left[:,:32];v=(s[:32,None]*right[:32])@z.T
 tail=np.linalg.norm(s[32:]);err=np.linalg.norm(core-(left[:,:32]*s[:32])@right[:32])
 if not np.isclose(err,tail,rtol=1e-8,atol=1.e-11):
  # A small discarded spectrum need not be accurately measurable relative
  # to the discarded part. Check the backward error in the original norm.
  n=len(s)
  scale=np.linalg.norm(core)
  assert scale>0 and np.isfinite(scale)
  e=n*np.finfo('f8').eps
  delta=np.linalg.norm(core-(left*s)@right)
  gram=max(np.linalg.norm(left.T@left-np.eye(n),ord=2),np.linalg.norm(right@right.T-np.eye(n),ord=2))
  alternate=scipy.linalg.svd(core,full_matrices=False,compute_uv=False,lapack_driver='gesvd')
  tail2=np.linalg.norm(alternate[32:])
  dsv=np.linalg.norm(s-alternate)
  # Require both decompositions to agree in norm, including the discarded tail.
  assert np.all(np.isfinite([delta,gram,err,tail,tail2,dsv]))
  assert delta/scale<=e and gram<=e and dsv/scale<=e
  assert abs(err-tail)<=delta+gram*tail+e*scale
  assert abs(err-tail2)<=e*scale and abs(err-tail)<=e*scale
  fp_events.append([int(alg._svd_id.rsplit('_',1)[1]),scale,err,tail,tail2,delta,gram,dsv,e])
  print('SVD-CHECK',TASK,alg._svd_id,scale,err,tail,tail2,delta,gram,dsv,e,flush=True)
 assert np.max(abs(out.T@out-np.eye(32)))<1.e-9
 return gpu32(out),gpu32(v),[float(tail),float(err),float(np.linalg.norm(s))]

iv.install()

vscope=('rosters.json','mview.py','viewmodel.py','viewtrain.py','devprobe.py','train.py','iv.py','protocol.json','readout.json')
DIR=C/'analysis'
EX=DIR/'paired'/SZ/TASK
spec=S/'readout.json'
PARS=json.loads(spec.read_text())
def pth(mode,seed,m,idx):return EX/mode/f'{m}_{seed}_{idx}.npz'
def sealed():return DIR/'triallock'/SZ/(TASK+'.json')
def book():return {f:sha(S/f) for f in vscope}
def done(path):
 j=path.with_suffix('.json')
 if not j.is_file():return False
 a=json.loads(j.read_text())
 assert path.is_file() and a['sha']==sha(path) and a['codes']==book()
 return True
def close():
 selections={};scores={};ref={};ids={}
 for m in METHODS:
  vals=[]
  for k in range(len(PARS['rates'][m])):
   z=[]
   for seed in SEEDS:
    p=pth('val',seed,m,k)
    assert done(p),p
    a=loadz(p)
    assert not {'test','ty','held','tpred'}.intersection(a.keys())
    assert list(a['ticks'])==[336,342,348,354,360] and len(a['server'])==360
    assert a['seed']==seed and a['method']==m and a['idx']==k and a['size']==SZ and a['task']==TASK
    assert a['roster']==ids.setdefault(seed,str(a['roster']))
    np.testing.assert_equal(a['valid'][:,0],(a['vpred']==a['vy']).mean(1))
    z.append(a['valid'].mean(0));ref[p.name]=sha(p)
   vals.append(np.mean(z,axis=0).tolist())
  scores[m]=vals;selections[m]=int(np.argmax(np.array(vals)[:,0]))
 out=dict(size=SZ,task=TASK,choice=selections,scores=scores,files=ref,codes=book(),scope='held')
 p=sealed()
 if p.exists():assert json.loads(p.read_text())==out
 else:stamp(p,out)
 print('READOUT_LOCK',SZ,TASK,selections,sha(p),flush=True)
def grid(mode):
 return PARS['rates'] if mode!='check' else PARS['smoke']
class Paired:
 def __init__(self,mode,seed,d):
  self.d=d
  self.test=mode=='held'
  self.mode=mode;self.seed=seed
  branch=Branch(*PARS['branch'])
  if self.test:
   assert sealed().is_file()
   self.frozen=json.loads(sealed().read_text())
   assert self.frozen['codes']==book() and self.frozen['scope']=='held'
  self.view=view=Joint(d,seed,branch,self.test)
  self.config=prep_long(d,seed,360)
  bank,A,B,head,(owner,active,batches)=self.config
  self.valid=Record(d,2,False)
  if self.test:
   self.fset=Record(d,1,True);self.hset=Record(d,3,True)
   self.valid=Record(d,2,True)
  self.diffs=view.demo(A,B,head)
  self.newbank=None;self.sub=None
  self.roster=hashfields(owner,active,batches)
  assert self.roster==json.loads((S/'rosters.json').read_text())[SZ+'_'+TASK][str(seed)]
 def run(self,m,idx):
  n=360;mode=self.mode;seed=self.seed
  assert m in METHODS and seed in SEEDS
  dest=pth(mode,seed,m,idx)
  if done(dest):return
  if self.test:assert self.frozen['choice'][m]==idx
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
   if (self.test and bins(t)) or (t>=336 and t%6==0):collect(t,state)
   if t%60==0 and m=='fedtwincast':
    print('PHASE',TASK,m,seed,idx,t,round(time.perf_counter()-tbegin,1),flush=True)
  valid=np.array(valid);valpred=np.array(valpred)
  cc=np.asarray(roll);ee=np.asarray(terminal)
  cost=np.vstack([np.zeros(9,dtype=np.int64),cc[:-1]]).cumsum(0)+ee
  assert np.all(cost[:,4:8].sum(1)==cost[:,8]) and np.all(np.diff(cost[:,8])>0)
  out=dict(fp_events=np.asarray(fp_events,dtype='f8').reshape(-1,9),ticks=ticks,valid=valid,vpred=valpred.astype('uint8'),vy=self.valid.y.astype('uint8'),server=sig,
      cont=cc,final=ee,cost=cost,rates=lrs,roster=roster,owner=owner,active=active,batches=batches.astype('i4'),
      task=TASK,method=m,seed=seed,idx=idx,size=SZ,mode=mode,lr0=lr0,initmax=initmax)
  if m=='fedtwincast':
   out.update(effects=np.asarray(wire.present),wire=wire.hashes)
  if m=='fedotab':out.update(fits=np.array(otab),individual=livemetrics)
  assert np.isfinite(valid).all() and len(valid)==(66 if self.test else 5)
  out['dcheck']=self.diffs;out['readout']=view.fitref
  if m=='fedsb':out['basis_ratio']=ratio;out['basis_sha']=hashfields(take(a),take(b0))
  if m=='fedtwincast':out['sensitivity']=bank.weight
  out['roster']=roster
  if self.test:
   ref=pth('val',seed,m,idx)
   assert done(ref) and sha(ref)==self.frozen['files'][ref.name]
   raw=loadz(ref)
   for key in ('vy','server','cont','final','rates','cost','roster','readout'):
    assert np.array_equal(raw[key],out[key]),(SZ,TASK,m,seed,idx,key)
   for key in ('ticks','valid','vpred'):
    assert np.array_equal(raw[key],out[key][-5:]),(SZ,TASK,m,seed,idx,key)
   if m=='fedtwincast':
    for key in ('sensitivity','wire','effects'):assert np.array_equal(raw[key],out[key])
   out.update(train=fitmetrics,test=testmetrics,tpred=np.array(testpred,dtype='u1'),ty=self.hset.y.astype('u1'),tce=testcost[0])
  else:
   # Regenerate participants from seed when releasing the compact scan trace.
   for key in ['owner','active','batches']:out.pop(key)
  dest.parent.mkdir(parents=True,exist_ok=True)
  mid=dest.with_suffix('.stage')
  with mid.open('wb') as f:np.savez_compressed(f,**out)
  mid.replace(dest)
  with np.load(dest,allow_pickle=False) as z:
   for key in z.files:assert np.array_equal(z[key],out[key]),key
  stamp(dest.with_suffix('.json'),dict(size=SZ,task=TASK,seed=seed,method=m,idx=idx,rate=lr0,roster=roster,
    sha=sha(dest),codes=book(),seconds=time.perf_counter()-tbegin,rounds=n,phase=mode,
    confirm=sha(sealed()) if self.test else None,peak=torch.cuda.max_memory_reserved()))
  print('DONE',mode,SZ,TASK,seed,m,idx,lr0,round(valid[-5:,0].mean()*100.,3),round(time.perf_counter()-tbegin,2),torch.cuda.max_memory_reserved()//2**20,flush=True)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser()
 p.add_argument('mode',choices=('check','val','close','held'))
 p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
 p.add_argument('--methods',nargs='+',default=METHODS)
 p.add_argument('--idx',nargs='+',type=int)
 args=p.parse_args()
 if args.mode=='close':close();sys.exit()
 assert set(args.seeds)<=set(SEEDS) and set(args.methods)<=set(METHODS)
 d=Last(float(os.environ.get('FRACTION','.14')))
 for seed in args.seeds:
  paired=None
  for m in args.methods:
   ks=args.idx if args.idx is not None else list(range(len(grid(args.mode)[m])))
   if args.mode=='held':ks=[json.loads(sealed().read_text())['choice'][m]]
   for k in ks:
    if done(pth(args.mode,seed,m,k)):continue
    if paired is None:paired=Paired(args.mode,seed,d)
    paired.run(m,k)
  del paired
 print('END_JOINT',args.mode,SZ,TASK,args.methods,flush=True)
