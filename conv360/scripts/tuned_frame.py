"""Validation-locked single-frame preconditioner. See FRAME_PROTOCOL.txt."""
import shapeopt as so
from rankscan import *
import argparse, fcntl
tag='fedtwincast'
base0=DIR/'single_frame'/SZ/TASK
destination=DIR/'tuned_frame'/SZ/TASK
choice_file=destination/'selection.json'
MENU=[('ce',0.),('white',.004),('blend',.004),('blend',.012),('soft',.008),('soft',.012),('soft',.016)]
def code_id():return sha(S/'FRAME_PROTOCOL.txt')
marker=DIR/'rank_choice.json'
def codes():
 return {**book(),**{k:sha(S/k) for k in ['rankpush.py','rankscan.py','uplink.py','single_frame.py','shapeopt.py','tuned_frame.py']}}
def settings():
 memo=json.loads(marker.read_text())
 assert memo['scheme']==vars(cases()[memo['result']+'0'][0])
 for k,v in memo['codes'].items():assert codes()[k]==v
 assert len(memo['records'])==72 and 0<memo['bytes']<=3200
 frozen=json.loads(sealed().read_text())
 assert frozen['codes']==book() and frozen['scope']=='held'
 assert memo['scheme']==vars(Spectral(4,2,1.))
 return Spectral(2,2,1.),frozen['choice'][tag],1184
def art(mode,seed):
 if mode=='val' and arm==0:return base0/mode/f'{seed}.npz'
 return destination/mode/(f'{seed}_{arm}.npz' if mode=='val' else f'{seed}.npz')
def validate(mode,seed):
 p=art(mode,seed)
 if not p.with_suffix('.json').is_file():return False
 sel,idx,n=settings();q=json.loads(p.with_suffix('.json').read_text())
 assert q['sha']==sha(p) and q['seed']==seed and q['phase']==mode
 assert q['size']==SZ and q['task']==TASK and q['idx']==idx
 assert q['choice']==sha(marker) and q['rate_lock']==sha(sealed())
 if mode=='val' and arm==0:
  assert all(q['source'][k]==v for k,v in codes().items() if k not in ['shapeopt.py','tuned_frame.py'])
 else:
  assert q['source']==codes() and q['rule']==arm and q['plan']==code_id()
  if mode=='held':assert sha(choice_file)==q['receipt']
 return True
def freeze(write=False):
 global arm
 files={}; scores=[];costs=set();rosters={};targets={}
 for arm in range(7):
  batch=[]
  for seed in SEEDS:
   assert validate('val',seed),(seed,arm)
   p=art('val',seed);z=loadz(p)
   assert not {'ty','test','tce','tpred'}.intersection(z)
   assert z['valid'].shape==(5,3)
   assert np.array_equal(z['ticks'],np.arange(336,361,6))
   assert np.array_equal(z['valid'][:,0],(z['vy']==z['vpred']).mean(1))
   assert z['roster']==rosters.setdefault(seed,str(z['roster']))
   assert z['readout']==targets.setdefault(seed,str(z['readout']))
   costs.add(int(z['cost'][-1,8]))
   rate=MENU[arm][1] or PARS['rates'][tag][settings()[1]]
   assert np.array_equal(z['rates'],[rate*sched(i,'decay') for i in range(1,361)])
   files[f'{seed}_{arm}']=sha(p)
   batch.append(z['valid'])
  scores.append(np.array(batch).mean(axis=(0,1)).tolist())
 assert len(costs)==1
 arm=int(np.argmax(np.asarray(scores)[:,0]))
 record=dict(model=SZ,task=TASK,choice=arm,plan=code_id(),source=codes(),scores=scores,files=files,cost=costs.pop(),lock=sha(sealed()))
 if write and not choice_file.exists():stamp(choice_file,record)
 assert json.loads(choice_file.read_text())==record
 print('TUNED_CHOICE',SZ,TASK,arm,record['scores'][0],record['scores'][arm],sha(choice_file),flush=True)
def run(d,mode,seed):
 if validate(mode,seed):return
 trial=mode=='held';sel,idx,pbytes=settings()
 assert seed in SEEDS
 if trial:assert validate('val',seed)
 tl=time.perf_counter();p=art(mode,seed)
 job=Paired(mode,seed,d);view=job.view
 bank,A,B,head,(owner,active,batches)=job.config
 locked=json.loads(sealed().read_text())
 original=pth('val',seed,tag,idx)
 assert locked['files'][original.name]==sha(original)
 ref=loadz(original)
 assert ref['roster']==job.roster and ref['readout']==view.fitref
 bank=view.calibration(bank,A,B,head)
 assert np.array_equal(bank.weight,ref['sensitivity'])
 prior0=b.smooth_prior(np.full((24,400),10,'i4'))
 prior=np.concatenate([prior0,np.repeat(prior0[-1:],336,axis=0)])
 full=np.ones((24,360,10),'i4')
 wire=Causal(bank,prior,full)
 feedback=np.r_[payload(full[:,:24]),np.full(336,24*41+40+30)]
 method,rate=MENU[arm]
 lr=rate or PARS['rates'][tag][idx]
 com=so.Shaped(B,lr,sel,so.options()[method],so.spectrum(d,view)) if arm else RankPush(B,lr,sel)
 # 2 x 32 FP16 coordinates, 2 x 2048 indices, and 2 x 8 FP16 scales.
 low=com.code.low
 assert low.k==128 and low.bits==2 and low.step==4
 low.g=256
 low.amount=32*low.k//low.step+2*32*low.k//low.g
 com.code.amount=64*sel.k+low.amount
 assert com.code.amount==pbytes==128+1024+32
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
  if t%60==0:print('TUNED_FRAME',SZ,TASK,mode,seed,t,round(time.perf_counter()-tl,2),flush=True)
 assert np.array_equal(rates,[lr*sched(i,'decay') for i in range(1,361)])
 costs=np.cumsum(fees,0)
 assert np.array_equal(costs[:,[0,2,3,4,6,7]],ref['cost'][:,[0,2,3,4,6,7]])
 assert len(server)==len(com.comm)==360
 assert np.array_equal(costs[:,5],8*(1184+56)*np.arange(1,361))
 assert fees[-1][8]==19406 and costs[-1,8]==costs[-1,4]+360*19406-12*23
 assert costs[-1,8] < comm([sizebase(head),view.cost,SZ_AB],[],[])[4]+19440*360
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
 stamp(p.with_suffix('.json'),dict(sha=sha(p),source=codes(),seed=seed,phase=mode,size=SZ,task=TASK,idx=idx,rule=arm,plan=code_id(),receipt=sha(choice_file) if trial else '',rate=lr,
     rate_lock=sha(sealed()),choice=sha(marker),seconds=time.perf_counter()-tl,peak=torch.cuda.max_memory_reserved()))
 print('END_TUNED_FRAME',SZ,TASK,mode,seed,idx,pbytes,costs[-1,8],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('phase',choices=['val','seal','held'])
 p.add_argument('--seeds',type=int,nargs='+',choices=SEEDS,default=SEEDS)
 p.add_argument('--index',type=int,nargs='+',choices=range(1,7),default=range(1,7))
 args=p.parse_args()
 destination.mkdir(exist_ok=True,parents=True)
 if args.phase=='seal':
  freeze(True)
 else:
  if args.phase=='held':freeze()
  data=Last(float(os.environ.get('FRACTION','.14')))
  for i in (args.index if args.phase=='val' else [arm]):
   arm=i
   for seed in args.seeds:
    f=art(args.phase,seed)
    f.parent.mkdir(exist_ok=True,parents=True)
    with f.with_suffix('.lock').open('a') as lock:
     try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
     except BlockingIOError:continue
     if not validate(args.phase,seed):
      print("MENU",SZ,TASK,args.phase,arm,seed,flush=True)
      run(data,args.phase,seed)
 print("END_MENU",SZ,TASK,args.phase,flush=True)
