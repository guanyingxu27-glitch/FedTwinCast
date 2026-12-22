"""Training-only server preconditioning ablation. Readout and uncompressed delivery
are kept fixed in this screening stage. Only the server optimizer changes.
"""
from rankpush import *
from dataclasses import dataclass
@dataclass(frozen=True)
class Shape:
 scale:float
 power:float
 align:bool
 shrink:float
def options():
 return {
  'ce':Shape(0.,0.,False,0.),
  'ridge':Shape(0.,0.,False,.004),
  'white':Shape(.25,-.5,False,0.),
  'flat':Shape(4.,-.5,False,0.),
  'prior':Shape(.25,.25,False,0.),
  'gate':Shape(1.,.5,True,0.),
  'blend':Shape(.25,-.5,False,.004),
  'soft':Shape(4.,-.5,False,.004)}
def spectrum(d,view):
 # The teacher/calibration split alone determines this preconditioner.
 # No new client statistics. Ignore the right padding of the 1.5B descriptor.
 raw=view.dev['phi'][np.flatnonzero(d.meta[:,1]==0)]
 width=SZ_A//128
 assert raw.shape[1]==2048 and torch.all(raw[:,width:]==0)
 X=raw[:,:width].double()
 mat=X.T@X
 mat*=width/torch.trace(mat)
 mu,V=scipy.linalg.eigh(take(mat),driver='evd',check_finite=True)
 assert mu.min()>-1.e-9 and abs(mu.sum()-width)<1.e-7
 return np.maximum(mu,0.),V
def make_filter(spec,shape):
 eig,U=spec
 if not shape.scale:return None
 f=(1.+shape.scale*eig)**shape.power
 if shape.align:f=(shape.scale*eig/(1.+shape.scale*eig))**shape.power
 f/=np.sqrt(np.mean(f*f))
 white=np.eye(2048)
 n=len(eig)
 white[:n,:n]=(U*f)@U.T
 assert np.max(np.abs(white-white.T))<1.e-10
 assert np.isclose((white*white).sum(),2048.) and np.max(f)<20
 return gpu32(white)
class Shaped(RankPush):
 def __init__(self,B,eta,sel,shape,spec):
  super().__init__(B,eta,sel);self.init=B.detach().clone()
  self.proj=make_filter(spec,shape);self.shrink=shape.shrink
  self.lr=eta
 def push(self,eta,delta,active):
  prior=self.server.B.detach().clone()
  full=super().push(eta,delta,active)
  if self.proj is None and not self.shrink:return full
  with torch.no_grad():
   step=full-prior
   if self.proj is not None:step=step@self.proj
   if self.shrink:step=step-(self.shrink*eta/self.lr)*(prior-self.init)
   self.server.B.copy_(prior+step)
   assert self.server.B.isfinite().all()
   return self.server.B.detach()
D0=DIR/'shapeprobe'/SZ/TASK
def cases():
 return {label+str(i):(loss,lr) for label,loss in options().items() for i,lr in enumerate((.004,.012))}
def develop(seed,items):
 assert seed in SEEDS
 d=Last(.14)
 bank,A,B,head,(owner,active,batches)=prep_long(d,seed,360)
 view=Joint(d,seed,Branch(*PARS['branch']),False)
 valid=Record(d,2,True)
 assert not view.held
 spec=spectrum(d,view);roster=hashfields(owner,active,batches)
 for name in items:
  tic=time.perf_counter()
  rule,rate=cases()[name];sel=Spectral(4,2,1.)
  p=D0/str(seed)/(name+'.npz')
  codes={**book(),'uplink.py':sha(S/'uplink.py'),'rankpush.py':sha(S/'rankpush.py'),'shapeopt.py':sha(Path(__file__))}
  if p.with_suffix('.json').is_file():
   r=json.loads(p.with_suffix('.json').read_text())
   assert r['sha']==sha(p) and r['codes']==codes
   continue
  com=Shaped(B,rate,sel,rule,spec)
  current=B;sig=[];vals=[];pred=[];ticks=[]
  for t,(ix,batch) in enumerate(zip(active,batches),1):
   delta=view.local(A,head,current.repeat(8,1,1),batch)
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
  print('SHAPE',SZ,TASK,name,rate,round(accuracy*100,4),com.code.amount,z['basis_bytes'],round(z['elapsed'],2),z['peak']//2**20,flush=True)
 print('END_SHAPE',SZ,TASK,seed,items,flush=True)
if __name__=='__main__':develop(int(sys.argv[1]),sys.argv[2:] or list(cases()))
