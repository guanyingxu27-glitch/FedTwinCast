"""Validation-only check of client confidence before rank-four feedback.
This is an exploratory optimization control, separate from the method's protection.
All evaluations use unmodified shared logits. No tuning runs on test features.
"""
from rankpush import *
D0=DIR/'lossprobe'/SZ/TASK
from dataclasses import dataclass
@dataclass(frozen=True)
class Loss:
 temperature:float
 alpha:float
 smooth:float
 robust:float
class Learning(Joint):
 def update(self,A,head,start,indices,rule,eta=.04):
  assert not self.held and indices.shape==(2,8,8)
  z=start.detach()
  for ids in indices:
   c=self.batch(ids.flatten())
   z=z.detach().requires_grad_()
   y=self.full(self.d,c,A,z,head)
   if rule.alpha:
    ix=c['index']
    z0=self.branch.mix*self.dev['orig'][ix]+(1.-self.branch.mix)*self.dev['fused'][ix]
    y=y-rule.alpha*z0
   T=rule.temperature
   loss=F.cross_entropy(y/T,c['y'],reduction='none',label_smoothing=rule.smooth)*T
   if rule.robust:
    loss=loss*torch.rsqrt(1.+rule.robust*loss.detach().square())
   g,=torch.autograd.grad(loss.reshape(8,8).mean(1).sum(),z)
   scale=torch.linalg.vector_norm(g,dim=(1,2),keepdim=True).clamp_min(1.)
   z=z.detach()-eta*g/scale
  return (start.detach()-z)/(2*eta)
def options():
 return {'ce':Loss(1.,0.,0.,0.),'soft':Loss(1.,0.,.012,0.),
         'cold':Loss(.7,0.,0.,0.),'warm':Loss(1.3,0.,0.,0.),
         'half':Loss(.75,.5,0.,0.),'tilt':Loss(1.,.5,0.,0.),
         'trim':Loss(1.,0.,0.,.125),'shift':Loss(.75,.25,0.,.125)}
def cases():
 return {label+str(i):(loss,lr) for label,loss in options().items() for i,lr in enumerate((.004,.012))}
def develop(seed,items):
 assert seed in SEEDS
 d=Last(.14)
 bank,A,B,head,(owner,active,batches)=prep_long(d,seed,360)
 view=Learning(d,seed,Branch(*PARS['branch']),False)
 valid=Record(d,2,True)
 assert not view.held
 cache={};roster=hashfields(owner,active,batches)
 for name in items:
  tic=time.perf_counter()
  rule,rate=cases()[name];sel=Spectral(4,2,1.)
  p=D0/str(seed)/(name+'.npz')
  codes={**book(),'uplink.py':sha(S/'uplink.py'),'rankpush.py':sha(S/'rankpush.py'),'trainloss.py':sha(Path(__file__))}
  if p.with_suffix('.json').is_file():
   r=json.loads(p.with_suffix('.json').read_text())
   assert r['sha']==sha(p) and r['codes']==codes
   continue
  com=RankPush(B,rate,sel)
  current=B;sig=[];vals=[];pred=[];ticks=[]
  for t,(ix,batch) in enumerate(zip(active,batches),1):
   delta=view.update(A,head,current.repeat(8,1,1),batch,rule)
   current=com.push(rate*sched(t,'decay'),delta,ix)
   sig.append(hasher(take(current)))
   if t in [24,60,120,180,240,300,336,342,348,354,360]:
    v,o,_=valid.evaluate(view,A,current,head)
    ticks.append(t);vals.append(v);pred.append(o)
  accuracy=np.array(vals)[-5:,0].mean()
  r=dict(ticks=ticks,valid=vals,vpred=np.array(pred,dtype='u1'),vy=valid.y.astype('u1'),
    energy=com.metrics,server=sig,uplink=com.comm)
  assert np.isfinite(r['energy']).all() and len(com.comm)==len(sig)==360
  assert (np.array(r['vpred'])==r['vy']).mean()==np.mean(np.array(vals)[:,0]) or np.isclose((r['vpred']==r['vy']).mean(),np.mean(np.array(vals)[:,0]))
  p.parent.mkdir(parents=True,exist_ok=True)
  f=p.with_suffix('.part')
  with f.open('wb') as fp:np.savez_compressed(fp,**r)
  f.replace(p)
  z=dict(rule=vars(rule),model=SZ,task=TASK,seed=seed,trial=name,spec=vars(sel),lr=rate,performance=accuracy,
    uplink_bytes=com.code.amount,basis_bytes=0,
    sha=sha(p),codes=codes,roster=roster,elapsed=time.perf_counter()-tic,peak=torch.cuda.max_memory_reserved())
  if name in ('ce0','ce1') and seed==62001:
   check=loadz(DIR/'rankdev'/SZ/TASK/str(seed)/('c'+name[-1]+'.npz'))
   assert all(np.array_equal(check[k],v) for k,v in r.items())
  stamp(p.with_suffix('.json'),z)
  print('LOSSTEST',SZ,TASK,name,rate,round(accuracy*100,4),com.code.amount,z['basis_bytes'],round(z['elapsed'],2),z['peak']//2**20,flush=True)
 print('END_LOSSTEST',SZ,TASK,seed,items,flush=True)
if __name__=='__main__':develop(int(sys.argv[1]),sys.argv[2:] or list(cases()))
