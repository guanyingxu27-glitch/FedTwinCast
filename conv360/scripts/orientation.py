"""Do not read held-out feature caches or predictions. See ORIENT.txt."""
import argparse,fcntl
from shapeopt import *
from itertools import product
TRIALS=[''.join(c) for c in product('TW','01','012')]
DEV=DIR/'orientation'/SZ/TASK
def amounts(key):
 assert key in TRIALS
 return (.004,.008,.012)[int(key[2])]
def prior_key():
 return 'T00' if SZ=='q30'and TASK=='banking' else 'T02'
def codes():
 return {**book(),**{k:sha(S/k) for k in ['rankpush.py','uplink.py','shapeopt.py','orientation.py','ORIENT.txt']}}
def operator(d,view,axis):
 assert not view.held
 part=np.flatnonzero(d.meta[:,1]==0)
 phi=view.dev['phi'][part]
 n=SZ_A//128
 assert phi.shape[1]==2048 and torch.count_nonzero(phi[:,n:])==0
 X=phi[:,:n].double()
 if axis=='T':return make_filter(spectrum(d,view),options()['soft'])
 if axis=='W':
  labels=torch.as_tensor(d.meta[part,3],device='cuda',dtype=torch.long)
  Y=F.one_hot(labels,num_classes=len(view.dev['code'])).double()
  freqs=Y.sum(0)
  assert freqs.min()>0
  means=Y.T@X/freqs[:,None]
  R=X-means[labels]
  assert (Y.T@R).abs().max()<1.e-9
  X=R
 elif axis=='L':
  X=view.dev['code'].double()
  assert X.shape[1]==32
 else:raise ValueError(axis)
 cov=X.T@X;w=len(cov)
 cov*=w/torch.trace(cov)
 mu,U=scipy.linalg.eigh(take(cov),driver='evd')
 assert mu.min()>-1.e-8 and abs(mu.sum()-w)<1.e-7
 mu=np.maximum(mu,0.)
 if axis=='W':return make_filter((mu,U),options()['soft'])
 gain=1/np.sqrt(1+4*mu)
 gain/=np.sqrt(np.mean(gain**2))
 Q=(U*gain)@U.T
 assert abs((Q**2).sum()-32)<1.e-9
 return gpu32(Q)
class Oriented(RankPush):
 def __init__(self,B,key,filters):
  self.key=key;self.lr=amounts(key)
  super().__init__(B,self.lr,Spectral(4,2,1.))
  self.prior=B.detach().clone()
  self.left=filters.get('L') if key[1]=='1' else None
  assert (self.left is None)==(key[1]=='0')
  self.right=filters[key[0]]
 def push(self,eta,delta,active):
  before=self.server.B.detach().clone()
  full=super().push(eta,delta,active)
  with torch.no_grad():
   step=(full-before)@self.right
   if self.left is not None:step=self.left@step
   step=step-(.004*eta/self.lr)*(before-self.prior)
   self.server.B.copy_(before+step)
   assert self.server.B.isfinite().all()
   return self.server.B.detach()
def run(d,seed,stage,keys):
 calc=stage=='paired'
 assert seed in (SEEDS[2:]if calc else SEEDS[:2])
 bank,A,B,head,(owner,active,batches)=prep_long(d,seed,360)
 view=Joint(d,seed,Branch(*PARS['branch']),False)
 assert not view.held and np.all(d.meta[batches,1]==1)
 valid=Record(d,2,True)
 signature=hashfields(owner,active,batches)
 folder=DEV/stage/str(seed);folder.mkdir(exist_ok=True,parents=True)
 ops={}
 if calc:
  assert len(keys)==1 and json.loads((S/'pick_orientation.json').read_text())['selected']==keys[0]
  bank=view.calibration(bank,A,B,head)
  prior0=b.smooth_prior(np.full((24,400),10,'i4'))
  prior=np.concatenate([prior0,np.repeat(prior0[-1:],336,axis=0)])
 for key in keys:
  p=folder/(key+'.npz')
  with p.with_suffix('.lock').open('a')as fd:
   try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:continue
   record=p.with_suffix('.json')
   reg=dict(model=SZ,task=TASK,rate=amounts(key),seed=seed,spec=key,stage=stage,
     codes=codes(),roster=signature,selection=sha(S/'pick_orientation.json')if calc else '')
   if record.exists():
    z=json.loads(record.read_text())
    assert z['sha']==sha(p) and all(z[k]==v for k,v in reg.items())
    continue
   init=time.perf_counter()
   for a in [key[0]]+(['L']if key[1]=='1' else []):
    if a not in ops:ops[a]=operator(d,view,a)
   com=Oriented(B,key,ops);current=B
   if calc:wire=Causal(bank,prior,np.ones((24,360,10),'i4'))
   svals=[];pred=[];servers=[];steps=[];tx=[]
   for i,(ix,batch)in enumerate(zip(active,batches),1):
    at=gpu32(bank.decode(wire.state[0][ix]))if calc and i>1 else current.repeat(8,1,1)
    delta=view.local(A,head,at,batch)
    current=com.push(com.lr*sched(i,'decay'),delta,ix)
    servers.append(hasher(take(current)))
    if calc:
     base,work=wire.send(current)
     assert np.array_equal(base,np.repeat(base[:1],24,axis=0))
     assert np.all(work==work[0])and wire.present[-1][2]==0 and wire.costs[-1]==8432
     tx.append(wire.costs[-1])
    if i>=336 and i%6==0:
     st,ans,_=valid.evaluate(view,A,gpu32(bank.decode(work[0]))if calc else current,head)
     svals.append(st);pred.append(ans);steps.append(i)
   assert steps==[336,342,348,354,360] and len(com.comm)==len(servers)==360
   values=np.asarray(svals);hats=np.asarray(pred,dtype='u1');vy=valid.y.astype('u1')
   assert np.isfinite(values).all()
   np.testing.assert_allclose((hats==vy).mean(1),values[:,0],atol=1.e-9)
   f=p.with_suffix('.part')
   with f.open('wb')as buf:
    np.savez_compressed(buf,ticks=steps,valid=values,vpred=hats,vy=vy,
     server=servers,uplink=com.comm,down=tx,energy=com.metrics)
   f.replace(p)
   elapsed=time.perf_counter()-init
   stamp(record,dict(reg,sha=sha(p),acc=float(values[:,0].mean()),payload=com.code.amount,
     elapsed=elapsed,peak=torch.cuda.max_memory_reserved()))
   print('ORIENTATION',SZ,TASK,stage,seed,key,round(float(values[:,0].mean())*100,4),round(elapsed,1),torch.cuda.max_memory_reserved()//2**20,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('stage',choices=['dev','paired'])
 p.add_argument('--seeds',type=int,nargs='+')
 p.add_argument('--keys',nargs='+',choices=TRIALS)
 a=p.parse_args()
 d=Last(.128)
 for s0 in a.seeds or (SEEDS[:2]if a.stage=='dev'else SEEDS[2:]):
  run(d,s0,a.stage,a.keys or (TRIALS if a.stage=='dev' else [json.loads((S/'pick_orientation.json').read_text())['selected']]))
 print('END_ORIENTATION',SZ,TASK,a.stage,flush=True)
