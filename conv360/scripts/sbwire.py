"""Matched wireless control. Keep Fed-SB's fixed subspace and the unmodified
reliable-training schedule, then wrap its middle matrix in a systematic erasure code.
Wireless packaging and the last-complete-snapshot rule are experimental controls.
"""
from viewtrain import *
from viewradio import Panel, masks, window
import sbframe, fcntl, argparse
class Plain:
 def __init__(self,d):
  self.d=d;self.cost=0;self.fitref='plain';self.branch=Branch(.33,16,0)
 def batch(self,ids):return self.d.context(ids)
 def logits(self,d,c,a,b,head,base=None):return logits(d,c,a,b,head,base)
 def subspace(self,A,B,head):return Joint.subspace(self,A,B,head)
class Evaluate(Panel):
 @torch.no_grad()
 def predict(self,A,B,head,pin):
  pred=[];loss=[]
  for c in self.ctxs:
   y=self.view.logits(self.d,c,A,B,head,pin)
   pred.append(y.argmax(1).view(24,-1))
   loss.append(F.cross_entropy(y,c['y'],reduction='none').view(24,-1))
  out=take(torch.cat(pred,1).flatten())[self.back].astype('i2')
  ce=take(torch.cat(loss,1).flatten())[self.back].astype('f8')
  assert np.isfinite(ce).all()
  return np.r_[confusion(self.y,out,self.k),ce.mean()],out,ce
def local(view,head,ids,u,v,R,eta,pin):
 # One independent optimizer per selected receiver, reset at participation as in training.
 x=R.detach().clone().requires_grad_()
 opt=torch.optim.AdamW([x],lr=eta,weight_decay=.01)
 for js in ids:
  c=view.batch(js.ravel())
  q=view.logits(view.d,c,u,x@v,head,pin)
  obj=F.cross_entropy(q,c['y'],reduction='none').reshape(8,8).mean(1)
  opt.zero_grad(set_to_none=True);obj.sum().backward()
  with torch.no_grad():
   den=x.grad.square().sum((1,2)).sqrt().clamp(min=1.)[:,None,None]
   x.grad.div_(den)
  opt.step()
 return x.detach()
def script_ids():
 return {x:sha(S/x) for x in ['viewtrain.py','viewmodel.py','train.py','viewradio.py','sbframe.py','sbwire.py','mview.py','readout.json','protocol.json']}
class Control:
 def __init__(self,arm,seed):
  self.arm=arm;shared=arm=='shared';self.seed=seed
  lock=sealed() if shared else C/'locks'/(SZ+'_'+TASK+'.json')
  meta=json.loads(lock.read_text())
  self.signature=sha(lock)
  self.idx=int(meta['choice' if shared else 'picks']['fedsb'])
  p=pth('val',seed,'fedsb',self.idx) if shared else result('select',seed,'fedsb',self.idx)
  self.match=sha(p)
  assert self.match==meta['files'][p.name]
  self.ref=loadz(p)
  d=Last(float(os.environ.get('FRACTION','.13')))
  self.view=view=Joint(d,seed,Branch(*PARS['branch']),True) if shared else Plain(d)
  self.test=Evaluate(d,3,view);self.val=Evaluate(d,2,view)
  _,A,B,head,(owner,active,batches)=prep_long(d,seed,360)
  self.pin=(A,B);self.active=active;self.batches=batches;self.head=head
  self.roster=hashfields(owner,active,batches)
  assert self.roster==self.ref['roster'] and np.array_equal(self.ref['vy'],self.val.y)
  self.U,self.V,ratio=view.subspace(A,B,head);self.ratio=ratio
  self.basis=hashfields(take(self.U),take(self.V))
  if shared:assert self.basis==self.ref['basis_sha'] and self.ref['readout']==view.fitref
  self.dest=DIR/'sb_wire'/arm/SZ/TASK
  self.dest.mkdir(exist_ok=True,parents=True)
  self.uc=self.U.repeat(8,1,1)
  self.vc=self.V.repeat(8,1,1)
  self.code=script_ids()
 def path(self,p,k):return self.dest/f's{self.seed}_p{p:02d}_k{k}.npz'
 def matches(self,path):
  j=path.with_suffix('.json')
  if not j.exists():return False
  a=json.loads(j.read_text())
  assert a['lock']==self.signature and a['reference']==self.match and a['scripts']==self.code
  assert a['sha']==sha(path) and a['masks']==sha(window)
  return True
 def run(self,p,k):
  # -1 uses complete delivery and full precision. Check every round, not only the endpoint.
  dry=p==-1
  assert not dry or k==6
  path=self.path(p,k)
  if self.matches(path):return
  if not dry:assert self.matches(self.path(-1,6))
  start=time.perf_counter()
  actual=masks['observed'][p] if not dry else np.ones((24,360,10),'u1')
  assert actual.shape==(24,360,10)
  seen=np.zeros((24,32,32),'f4')
  cache=gpu32(seen);traj=[];servers=[];hashes=[];arrivals=[];ticks=[]
  valid=[];pred=[];test=[];tpred=[];cost=[];last=[]
  def score(t):
   W=cache@self.V
   v,y,l=self.val.predict(self.U,W,self.head,self.pin)
   valid.append(v);pred.append(y);ticks.append(t)
   if not dry:
    q,z,l=self.test.predict(self.U,W,self.head,self.pin)
    test.append(q);tpred.append(z)
    if t==360:last.append(l)
  score(0)
  for t,(ix,ids,lr) in enumerate(zip(self.active,self.batches,self.ref['rates']),1):
   local_r=local(self.view,self.head,ids,self.uc,self.vc,cache[ix],float(lr),self.pin)
   # The current mask has not entered training or aggregation.
   avg=take(local_r.mean(0))
   servers.append(hasher(avg))
   if t==1 or dry:assert servers[-1]==self.ref['server'][t-1],(SZ,TASK,self.seed,p,t)
   # Packets encode the complete current matrix, not a delta.
   obs=actual[:,t-1]
   seen,digest,used=sbframe.dispatch(avg,seen,t,k,obs)
   cache=gpu32(seen)
   hashes.append(digest);arrivals.append(used);traj.append(hasher(seen))
   if bins(t):score(t)
   if t%120==0:print('CODING',self.arm,SZ,TASK,self.seed,p,k,t,round(time.perf_counter()-start,2),flush=True)
  assert len(servers)==len(arrivals)==360 and len(ticks)==66
  assert np.array_equal(arrivals,(actual.sum(-1)>=k).T)
  assert np.array_equal(self.ref['vy'],self.val.y)
  if dry:
   assert np.array_equal(servers,self.ref['server'])
   assert np.array_equal(np.asarray(ticks)[-5:],self.ref['ticks'][-5:])
  new=self.ref['cont'].copy()
  assert np.all(new[:,1]==8*4096) and np.all(new[:,2]==4096) and np.all(new[:,6]==4320)
  new[:,2]=6830;new[:,6]=7390;new[:,8]=new[:,4:8].sum(1)
  data=dict(size=SZ,task=TASK,seed=self.seed,panel=p,k=k,roster=self.roster,readout=self.view.fitref,arm=self.arm,
    idx=self.idx,basis=self.basis,ratio=self.ratio,active=self.active,server=servers,wire=hashes,cache=traj,updated=arrivals,
    ticks=ticks,valid=valid,vy=self.val.y.astype('u1'),vpred=np.asarray(pred,'u1'),rates=self.ref['rates'],cost=np.cumsum(new,axis=0))
  if not dry:data.update(test=test,tpred=np.asarray(tpred,'u1'),ty=self.test.y.astype('u1'),tce=last[0])
  f=path.with_suffix('.part')
  with f.open('wb') as g:np.savez_compressed(g,**data)
  f.replace(path)
  stamp(path.with_suffix('.json'),dict(sha=sha(path),lock=self.signature,reference=self.match,scripts=self.code,
   masks=sha(window),arm=self.arm,size=SZ,task=TASK,seed=self.seed,panel=p,k=k,seconds=time.perf_counter()-start,peak=torch.cuda.max_memory_reserved()))
  print('END_CODING',self.arm,SZ,TASK,self.seed,p,k,round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser()
 ap.add_argument('arm',choices=['original','shared'])
 ap.add_argument('seed',type=int,choices=SEEDS)
 ap.add_argument('panels',nargs='*',type=int,choices=range(15))
 args=ap.parse_args()
 test=Control(args.arm,args.seed)
 for p in [-1]+args.panels:
  for k in ([6] if p==-1 else [6,3]):
   with test.path(p,k).with_suffix('.lock').open('a') as f:
    fcntl.flock(f,fcntl.LOCK_EX);test.run(p,k)
 print('FINISHED_SB',args.arm,args.seed,args.panels)
