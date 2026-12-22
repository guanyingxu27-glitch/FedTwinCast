"""Validation-gated paired optimizer ablation in the ten-packet experiment.
See SHAPE_PROTOCOL and the paired follow-up rule. The replayed plan is fixed:
do not optimize on test, or on the 4 confirmation seeds.
"""
import shapeopt as so
from rankscan import *
import argparse, fcntl
tag='fedtwincast'
ARM=os.environ['TMC_ARM']
assert ARM in ('identity','shaped')
destination=DIR/'packetshape'/SZ/TASK/ARM
PLAN='8f648a72404c1918113f6da683d3adb2d4a54dd7b718269043dca117f42ebedb'
rule='soft0' if SZ=='q30' and TASK=='banking' else 'soft1'
idx=int(rule[-1])
rate=(.004,.012)[idx]
which=rule[:-1] if ARM=='shaped' else 'ce'
marker=DIR/'rank_choice.json'
def codes():
 return {**book(),**{k:sha(S/k) for k in ['rankpush.py','rankscan.py','uplink.py','packetshape.py','shapeopt.py']}}
def settings():
 memo=json.loads(marker.read_text())
 assert memo['scheme']==vars(cases()[memo['result']+'0'][0])
 for k,v in memo['codes'].items():assert codes()[k]==v
 assert len(memo['records'])==72 and 0<memo['bytes']<=3200
 assert memo['scheme']==vars(Spectral(4,2,1.))
 return Spectral(**memo['scheme']),idx,memo['bytes']
def art(mode,seed):return destination/mode/f'{seed}.npz'
def validate(mode,seed):
 p=art(mode,seed)
 if not p.with_suffix('.json').is_file():return False
 sel,idx,n=settings();q=json.loads(p.with_suffix('.json').read_text())
 assert q['sha']==sha(p) and q['seed']==seed and q['phase']==mode
 assert q['size']==SZ and q['task']==TASK and q['idx']==idx
 assert q['source']==codes() and q['choice']==sha(marker) and q['plan']==PLAN and q['rate']==rate and q['arm']==ARM
 return True
def run(d,mode,seed):
 if validate(mode,seed):return
 trial=mode=='held';sel,idx,pbytes=settings()
 assert seed in SEEDS
 if trial:assert validate('val',seed)
 tl=time.perf_counter();p=art(mode,seed)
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
 wire=Causal(bank,prior,full)
 feedback=np.r_[payload(full[:,:24]),np.full(336,24*41+40+30)]
 lr=rate
 com=so.Shaped(B,lr,sel,so.options()[which],so.spectrum(d,view))
 assert com.code.amount==pbytes
 init=[sizebase(head),view.cost,8*32*33//2]
 ticks=[];train=[];test=[];pred=[];valid=[];vy=[];ce=[]
 def evaluate(t,W):
  q,o,_=job.valid.evaluate(view,A,W,head)
  ticks.append(t);valid.append(q);vy.append(o)
  if trial:
   train.append(job.fset.evaluate(view,A,W,head)[0])
   q,o,l=job.hset.evaluate(view,A,W,head)
   test.append(q);pred.append(o)
   if t==360:ce.append(l)
 fees=[];server=[];rates=[]
 if trial:evaluate(0,B)
 for t,(ix,items) in enumerate(zip(active,batches),1):
  current=gpu32(bank.decode(wire.state[0][ix])) if t>1 else B.repeat(8,1,1)
  g=view.local(A,head,current,items)
  eta=lr*sched(t,'decay');rates.append(eta)
  target=com.push(eta,g,ix);server.append(hasher(take(target)))
  base,work=wire.send(target)
  assert np.array_equal(base,np.repeat(base[:1],24,axis=0))
  assert np.all(work==work[0]) and wire.present[-1][2]==0 and wire.costs[-1]==8432
  fees.append(comm(init if t==1 else [],[pbytes]*8,[8432],int(feedback[t-1]),True))
  if (trial and bins(t)) or t>=336 and t%6==0:evaluate(t,gpu32(bank.decode(work[0])))
  if t%60==0:print('PACKETSHAPE',SZ,TASK,mode,seed,t,round(time.perf_counter()-tl,2),flush=True)
 assert np.array_equal(rates,[rate*sched(t,'decay') for t in range(1,361)])
 assert np.allclose(rates,np.asarray(ref['rates'])*(rate/.004),rtol=1.e-13,atol=1.e-15)
 costs=np.cumsum(fees,0)
 assert np.array_equal(costs[:,[0,2,3,4,6,7]],ref['cost'][:,[0,2,3,4,6,7]])
 assert len(server)==len(com.comm)==360
 out=dict(ticks=ticks,valid=valid,vpred=np.asarray(vy,'u1'),vy=job.valid.y.astype('u1'),roster=job.roster,
    server=server,rates=rates,energy=com.metrics,payload_bytes=pbytes,cost=costs,uplink=com.comm,wire=wire.hashes,
    effects=np.asarray(wire.present),readout=view.fitref,sensitivity=bank.weight)
 assert np.isfinite(com.metrics).all() and np.isfinite(valid).all()
 assert np.array_equal((out['vpred']==out['vy']).mean(1),np.array(valid)[:,0])
 if trial:
  copy=loadz(art('val',seed))
  for k,v in copy.items():
   held=np.asarray(out[k])
   if k in ('ticks','valid','vpred'):held=held[-5:]
   assert np.array_equal(v,held),k
  out.update(train=train,test=test,tpred=np.asarray(pred,'u1'),ty=job.hset.y.astype('u1'),tce=ce[0])
 p.parent.mkdir(exist_ok=True,parents=True)
 f=p.with_suffix('.part')
 with f.open('wb') as fp:np.savez_compressed(fp,**out)
 f.replace(p)
 stamp(p.with_suffix('.json'),dict(sha=sha(p),source=codes(),seed=seed,phase=mode,size=SZ,task=TASK,idx=idx,
     plan=PLAN,arm=ARM,rule=rule,rate=rate,choice=sha(marker),seconds=time.perf_counter()-tl,peak=torch.cuda.max_memory_reserved()))
 print('END_PACKETSHAPE',SZ,TASK,mode,seed,idx,pbytes,costs[-1,8],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('phase',choices=['val','held'])
 p.add_argument('--seeds',type=int,nargs='+',choices=SEEDS,default=SEEDS)
 args=p.parse_args()
 data=Last(float(os.environ.get('FRACTION','.14')))
 for seed in args.seeds:
  f=art(args.phase,seed)
  f.parent.mkdir(exist_ok=True,parents=True)
  with f.with_suffix('.lock').open('a') as l:
   try:fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:continue
   run(data,args.phase,seed)
 print("END_OPT_TEST",SZ,TASK,args.phase,flush=True)
