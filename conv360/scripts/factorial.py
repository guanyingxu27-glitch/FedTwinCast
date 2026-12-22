"""Locked cost/accuracy attribution. No search. See FACTORIAL.txt."""
import shapeopt as so
from rankscan import *
import argparse, fcntl
tag='fedtwincast'
destination=DIR/'factorial'/SZ/TASK
PLAN=sha(S/'FACTORIAL.txt')
rule='soft0' if SZ=='q30' and TASK=='banking' else 'soft1'
idx=int(rule[-1])
rate=(.004,.012)[idx]
marker=DIR/'rank_choice.json'
class Raw:
 amount=32*2048*4
 def compress(self,z):
  assert z.dtype==torch.float32 and tuple(z.shape)==(8,32,2048)
  return z.contiguous().view(torch.uint8).reshape(8,-1),float(z.double().square().sum().item())
 def decode(self,data,check):
  assert data.dtype==torch.uint8 and tuple(data.shape)==(8,self.amount)
  return data.clone().contiguous().view(torch.float32).reshape(8,32,2048)
def codes():
 return {**book(),**{k:sha(S/k) for k in ['rankpush.py','rankscan.py','uplink.py','packetshape.py','shapeopt.py','factorial.py']}}
def path(f,sd):return destination/f/(str(sd)+'.npz')
def previous(f,sd):return DIR/'packetshape'/SZ/TASK/('shaped' if f[0]=='1' else 'identity')/'held'/(str(sd)+'.npz')
def run(d,f,seed):
 mode='held'
 tic=time.perf_counter();tl=tic
 p=path(f,seed)
 prev=previous(f,seed);old=json.loads(prev.with_suffix('.json').read_text())
 assert old['sha']==sha(prev) and old['rate']==rate and old['choice']==sha(marker) and old['phase']=='held'
 assert all(codes()[k]==v for k,v in old['source'].items())
 orig=loadz(prev)
 filtered,framed,air=map(int,f)
 sel=Spectral(4,2,1.)
 which='soft' if filtered else 'ce'
 pbytes=2560 if framed else SZ_B
 assert SZ_B==Raw.amount
 job=Paired(mode,seed,d);view=job.view
 bank,A,B,head,(owner,active,batches)=job.config
 original=pth('val',seed,tag,0)
 assert done(original)
 assert PARS['rates'][tag][0]==.004
 ref=loadz(original)
 assert ref['roster']==job.roster and ref['readout']==view.fitref
 bank=view.calibration(bank,A,B,head)
 assert np.array_equal(bank.weight,ref['sensitivity'])
 prior0=b.smooth_prior(np.full((24,400),10,'i4'))
 prior=np.concatenate([prior0,np.repeat(prior0[-1:],336,axis=0)])
 full=np.ones((24,360,10),'i4')
 wire=Causal(bank,prior,full) if air else None
 feedback=np.r_[payload(full[:,:24]),np.full(336,24*41+40+30)]
 lr=rate
 com=so.Shaped(B,lr,sel,so.options()[which],so.spectrum(d,view))
 if not framed:com.code=Raw()
 assert com.code.amount==pbytes
 init=[sizebase(head),view.cost]+([8*32*33//2] if air else [])
 ticks=[];train=[];test=[];pred=[];valid=[];vy=[];ce=[]
 def evaluate(t,W):
  q,o,_=job.valid.evaluate(view,A,W,head)
  ticks.append(t);valid.append(q);vy.append(o)
  train.append(job.fset.evaluate(view,A,W,head)[0])
  q,o,l=job.hset.evaluate(view,A,W,head)
  test.append(q);pred.append(o)
  if t==360:ce.append(l)
 fees=[];server=[];rates=[]
 evaluate(0,B);target=B
 for t,(ix,items) in enumerate(zip(active,batches),1):
  current=gpu32(bank.decode(wire.state[0][ix])) if t>1 and air else target.repeat(8,1,1)
  g=view.local(A,head,current,items)
  eta=lr*sched(t,'decay');rates.append(eta)
  target=com.push(eta,g,ix);server.append(hasher(take(target)))
  if t==1 and framed:
   assert orig['uplink'][0]==com.comm[0] and server[0]==orig['server'][0]
  if air:
   base,work=wire.send(target)
   assert np.array_equal(base,np.repeat(base[:1],24,axis=0))
   assert np.all(work==work[0]) and wire.present[-1][2]==0 and wire.costs[-1]==8432
   fees.append(comm(init if t==1 else [],[pbytes]*8,[8432],int(feedback[t-1]),True))
   if bins(t):evaluate(t,gpu32(bank.decode(work[0])))
  else:
   fees.append(comm(init if t==1 else [],[pbytes]*8,[SZ_B]))
   if bins(t):evaluate(t,target)
  if t%60==0:print('FACTORIAL',SZ,TASK,f,seed,t,round(time.perf_counter()-tl,2),flush=True)
 assert np.array_equal(rates,[rate*sched(t,'decay') for t in range(1,361)])
 assert np.allclose(rates,np.asarray(ref['rates'])*(rate/.004),rtol=1.e-13,atol=1.e-15)
 costs=np.cumsum(fees,0)
 if air:assert np.array_equal(costs[:,[0,2,3,4,6,7]],ref['cost'][:,[0,2,3,4,6,7]])
 assert len(server)==len(com.comm)==360
 out=dict(ticks=ticks,valid=valid,vpred=np.asarray(vy,'u1'),vy=job.valid.y.astype('u1'),roster=job.roster,
    server=server,rates=rates,energy=com.metrics,payload_bytes=pbytes,cost=costs,uplink=com.comm,wire=wire.hashes if air else [],
    effects=np.asarray(wire.present) if air else [],readout=view.fitref,sensitivity=bank.weight)
 assert np.isfinite(com.metrics).all() and np.isfinite(valid).all()
 assert np.array_equal((out['vpred']==out['vy']).mean(1),np.array(valid)[:,0])
 for k in ['roster','readout','sensitivity','ticks','rates','vy']:assert np.array_equal(out[k],orig[k]),k
 if not framed:assert np.max(np.array(com.metrics)[:,2])==0.
 out.update(train=train,test=test,tpred=np.asarray(pred,'u1'),ty=job.hset.y.astype('u1'),tce=ce[0])
 for k in ('train','test','tpred','valid','vpred'):
  assert np.array_equal(out[k][0],orig[k][0]),k
 assert np.array_equal(out['ty'],orig['ty'])
 assert len(train)==len(test)==len(ticks)==66
 part=p.with_suffix('.part')
 with part.open('wb') as z:np.savez_compressed(z,**out)
 part.replace(p)
 stamp(p.with_suffix('.json'),dict(sha=sha(p),source=codes(),seed=seed,phase=mode,size=SZ,task=TASK,idx=idx,
  plan=PLAN,cell=f,rule=rule,rate=rate,reference=sha(prev),seconds=time.perf_counter()-tl,peak=torch.cuda.max_memory_reserved()))
 print('END_FACTOR',SZ,TASK,f,seed,pbytes,costs[-1,8],flush=True)
if __name__=='__main__':
 opt=['000','100','010','110','001','101']
 a=argparse.ArgumentParser()
 a.add_argument('--cells',nargs='+',choices=opt,default=opt)
 a.add_argument('--seeds',type=int,nargs='+',choices=SEEDS,default=SEEDS)
 a=a.parse_args();data=None
 for k in a.cells:
  for sd in a.seeds:
   p=path(k,sd)
   p.parent.mkdir(exist_ok=True,parents=True)
   with p.with_suffix('.lock').open('a') as fd:
    try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:continue
    if p.with_suffix('.json').exists():
     prev=json.loads(p.with_suffix('.json').read_text())
     assert prev['sha']==sha(p) and prev['source']==codes() and prev['plan']==PLAN and prev['reference']==sha(previous(k,sd))
     continue
    if data is None:data=Last(float(os.getenv('FRACTION','.135')))
    run(data,k,sd)
 print("DONE_FACTORS",SZ,TASK,flush=True)
