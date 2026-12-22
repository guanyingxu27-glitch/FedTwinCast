"""Reliable-link rights. Validation and test are separate phases.
Binary32 payloads are counted independently of a like-for-like datagram estimate."""
from closed import *
ALGS=['right','fedtwincast','fedex','fedotab','fedsb']
REF_RATES={'right':.004,'fedtwincast':.004,'fedex':.0005,'fedotab':.0001,'fedsb':.0005}
MULT=[1.,.5,2.]
SZ_A=2048*32*4;SZ_B=2048*32*4;SZ_R=32*32*4
SZ_AB=SZ_A+SZ_B
ALGS.extend(['ffa','avg','flex','rot'])
REF_RATES.update(ffa=.0005,avg=.0005,flex=.0005,rot=.0005)
ROOT_REL=ROOT/'repl24'/'large'/'retrain'/TASK
ROOT_REL.mkdir(parents=True,exist_ok=True)
def packet_cost(size):
 return int(size)+56*((int(size)+1343)//1344)
def comm(init,upload,downlink,feedback=0,raw=False,packets=None):
 up=int(sum(packet_cost(x) for x in upload))
 down=int(sum(packet_cost(x) for x in downlink)) if not raw else int(sum(downlink))
 cost=int(sum(packet_cost(x) for x in init))
 return [int(sum(init)),int(sum(upload)),int(sum(downlink)),int(feedback),cost,up,down,int(feedback),cost+up+down+int(feedback)]
def sizebase(head):
 return int(sum(x.nelement()*x.element_size() for x in head.values())+SZ_AB)
def next_path(seed,method,opt):
 return ROOT_REL/f'{method}_{seed}_{opt}.npz'
def validset(d,bank):
 return Dataset(d,bank,role=2)
def right(d,config,validation,seed,method,opt):
 start=time.perf_counter()
 path=next_path(seed,method,opt);stamp=path.with_suffix('.json')
 if stamp.exists():assert pdigest(path)==json.loads(stamp.read_text())['sha'];return
 bank,A,B,head,(owner,active,batches)=config
 lr=REF_RATES[method]*MULT[opt]
 server=Server(B,lr);prev=B
 allrecv=np.ones((24,24,10),'i4')
 if method=='fedtwincast':
  # The reliable run controls the delivery channel. The public prior is estimated
  # from a separate lossless calibration sequence. Future training examples never used.
  prior=b.smooth_prior(np.full((24,400),10,'i4'))
  wire=Causal(bank,prior,allrecv)
  feedback=payload(allrecv)
 else:wire=None
 costs=[];updates=[];model=[];bs=[];pred=[]
 for s,who in enumerate(active):
  init=[sizebase(head)] if s==0 else []
  if s==0 and wire:init.append(8*32*33//2)
  if s and wire:pt=gpu32(bank.decode(wire.state[0][who]))
  else:pt=prev.repeat(8,1,1)
  u=train_local(d,A,head,pt,batches[s])
  prev=server.push(u)
  updates.append(hasher(take(u)));model.append(hasher(take(prev)))
  if wire:
   saved,work=wire.send(prev)
   assert np.all(work==work[0]) and np.all(saved==saved[0])
   bs.append(bank.decode(work[0]))
   costs.append(comm(init,[SZ_B]*8,[wire.costs[-1]],int(feedback[s]),True))
  else:
   bs.append(take(prev).copy())
   costs.append(comm(init,[SZ_B]*8,[SZ_B]))
 assert len(bs)==24 and np.isfinite(bs).all()
 prediction=validation.predict(np.repeat(bs[-1][None],24,0))
 val=confusion(validation.y,prediction,validation.k)
 writer(path,output=bs,validation=prediction,vtruth=validation.y,metrics=val,upload=updates,server=model,comm=costs,
  comm_fields='init upload delivered feedback init_w upload_w delivery_w feedback_w total_w',
  active=active,batches=batches,owner=owner,wire=wire.hashes if wire else [],effects=wire.present if wire else [])
 dump(stamp,dict(task=TASK,seed=seed,method=method,lr=lr,multiplier=MULT[opt],elapsed=time.perf_counter()-start,sha=pdigest(path),
   participation=hashfields(owner,active,batches),validation=list(map(float,val)),tuning='final validation accuracy, mean of six seeds, tie priority 1x/0.5x/2x'))
 print('RIGHT',TASK,seed,method,lr,round(float(val[0]),6),round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':
 d=Last(.13)
 for n in map(int,sys.argv[1:]):
  config=prep(d,n);dev=validset(d,config[0])
  for opt in range(3):
   for name in ALGS[:2]:right(d,config,dev,n,name,opt)
