"""Trace one complete FTC-R4+ development run from the public inputs.
All reference hashes are read AFTER training. No peer search, validation
selection or test examples are required. See tools/prepare.sh.
"""
import shapeopt as so
from rankscan import *
import hashlib
def replay(seed):
 assert seed==62001 and TASK=='banking' and SZ in ('q15','q30')and __debug__
 tl=time.perf_counter()
 mode='val';d=Last(.14)
 which='soft';rate=.004 if SZ=='q30'else .012
 sel=Spectral(4,2,1.);pbytes=2560
 job=Paired(mode,seed,d);view=job.view
 bank,A,B,head,(owner,active,batches)=job.config
 assert PARS['rates']['fedtwincast'][0]==.004
 bank=view.calibration(bank,A,B,head)
 prior0=b.smooth_prior(np.full((24,400),10,'i4'))
 prior=np.concatenate([prior0,np.repeat(prior0[-1:],336,axis=0)])
 full=np.ones((24,360,10),'i4')
 wire=Causal(bank,prior,full)
 feedback=np.r_[payload(full[:,:24]),np.full(336,24*41+40+30)]
 lr=rate
 com=so.Shaped(B,lr,sel,so.options()[which],so.spectrum(d,view))
 assert com.code.amount==pbytes
 init=[sizebase(head),view.cost,8*32*33//2]
 ticks=[];valid=[];vy=[]
 def evaluate(t,W):
  q,o,_=job.valid.evaluate(view,A,W,head)
  ticks.append(t);valid.append(q);vy.append(o)
 fees=[];server=[];rates=[]

 for t,(ix,items) in enumerate(zip(active,batches),1):
  current=gpu32(bank.decode(wire.state[0][ix])) if t>1 else B.repeat(8,1,1)
  g=view.local(A,head,current,items)
  eta=lr*sched(t,'decay');rates.append(eta)
  target=com.push(eta,g,ix);server.append(hasher(take(target)))
  base,work=wire.send(target)
  assert np.array_equal(base,np.repeat(base[:1],24,axis=0))
  assert np.all(work==work[0]) and wire.present[-1][2]==0 and wire.costs[-1]==8432
  fees.append(comm(init if t==1 else [],[pbytes]*8,[8432],int(feedback[t-1]),True))
  if t>=336 and t%6==0:evaluate(t,gpu32(bank.decode(work[0])))
  if t%60==0:print('PACKETSHAPE',SZ,TASK,mode,seed,t,round(time.perf_counter()-tl,2),flush=True)
 assert np.array_equal(rates,[rate*sched(t,'decay') for t in range(1,361)])
 costs=np.cumsum(fees,0)
 assert len(server)==len(com.comm)==360
 out=dict(ticks=ticks,valid=valid,vpred=np.asarray(vy,'u1'),vy=job.valid.y.astype('u1'),roster=job.roster,
    server=server,rates=rates,energy=com.metrics,payload_bytes=pbytes,cost=costs,uplink=com.comm,wire=wire.hashes,
    effects=np.asarray(wire.present),readout=view.fitref,sensitivity=bank.weight)
 assert np.isfinite(com.metrics).all() and np.isfinite(valid).all()
 assert np.array_equal((out['vpred']==out['vy']).mean(1),np.array(valid)[:,0])

 assert not view.held
 return {k:np.asarray(v)for k,v in out.items()}
def main():
 out=replay(62001)
 path=DIR/'r4_check'/SZ/'banking_62001.npz'
 path.parent.mkdir(parents=True,exist_ok=True)
 if path.exists():
  z=loadz(path)
  assert set(z)==set(out)
  for k,v in z.items():assert np.array_equal(out[k],v)
 else:
  with path.open('xb')as dst:np.savez_compressed(dst,**out)
 expected=json.loads((S/'r4_reference.json').read_text())[SZ]
 assert len(expected)==len(out)==15
 mismatches=[]
 for k,v in out.items():
  result=hashlib.sha256(v.tobytes()).hexdigest()
  if result!=expected[k]:mismatches.append(k)
  print('ARRAY',k,v.dtype,v.shape,result,flush=True)
 print('VALIDATION',SZ,TASK,'rounds',len(out['server']),'predictions',out['vpred'].size,
       'accuracy',100*out['valid'][:,0].mean(),'total',out['cost'][-1,8].item(),flush=True)
 if mismatches:raise ValueError('Different from reference hardware: '+', '.join(mismatches))
 print('EXACT_R4',SZ,len(out),flush=True)
if __name__=='__main__':main()
