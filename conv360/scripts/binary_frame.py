"""Single-packet mode adaptation. Read DUAL.txt for the fixed validation gate."""
from rankscan import *
import argparse, fcntl
class BinaryChoice:
 """A rank-two, two-bit frame or a rank-four binary frame at the same rate."""
 def __init__(self,original):
  self.pair=original
  self.amount=original.amount
  assert self.amount==1184
  # Signed coefficient words, least significant component first.
  self.states=2.*((torch.arange(16,device='cuda')[:,None]>>torch.arange(4,device='cuda')[None,:])&1).float()-1.
  self.bits=torch.arange(8,device='cuda',dtype=torch.int32)
  self.trace=[]
 def to_binary(self,z):
  # Materialize the leading four vectors with deterministic sign convention.
  z64=z.double()
  eig,V=np.linalg.eigh(take(z64@z64.mT))
  v=V[:,:,-4:][:,:,::-1].copy()
  mx=np.argmax(abs(v),axis=1)
  v*=np.where(np.take_along_axis(v,mx[:,None,:],1)<0,-1.,1.)
  L=gpu32(v)
  target=z.view(8,32,4,512).transpose(1,2).contiguous()
  ctrl=L[:,None,:,:].transpose(-1,-2)@target
  unit=ctrl.abs().mean(-1)
  for turn in range(3):
   # Exhaustive choice of one of 16 signed products in each column.
   basis=L[:,None,:,:]*unit[:,:,None,:]
   atoms=basis@self.states.T
   cost=(atoms.square().sum(2)[:,:,:,None]-2*atoms.mT@target)
   which=cost.argmin(dim=2)
   signs=self.states[which].transpose(2,3)
   if turn==2:break
   D=(unit[:,:,:,None]*signs).transpose(1,2).reshape(8,4,-1)
   # Work with scale-normalized Gram matrices to retain stable directions.
   gram=D@D.mT
   norm=gram.diagonal(dim1=1,dim2=2).sum(1).clamp_min(1.e-18)
   g=gram/norm[:,None,None]+torch.eye(4,device=z.device)*1.e-5
   rhs=(z@D.mT)/norm[:,None,None]
   L=torch.linalg.solve(g.double(),rhs.mT.double()).mT.float()
   q=L[:,None,:,:].mT@target
   rhs=(q*signs).sum(3).clamp_min(0.)
   h=(L.mT@L)[:,None,:,:]*(signs@signs.mT)
   # Solve a four-coordinate least-squares fit. A negative scale is folded into the signs.
   lhs=h+torch.eye(4,device=z.device)*1.e-4
   unit=torch.linalg.solve(lhs.double(),rhs.unsqueeze(-1).double()).squeeze(-1).float().abs()
  norm=L.abs().amax(1).clamp_min(1.e-16)
  col=torch.round((127.*L)/norm[:,None,:]).clamp_(-127,127).to(torch.int8)
  # Unit scales account jointly for normalization and the code amplitude.
  scales=(unit*norm[:,None,:]).half().contiguous()
  values=(signs>0).to(torch.int32).reshape(8,1024,8)
  packed=(values<<self.bits).sum(-1).to(torch.uint8)
  msg=torch.cat((col.contiguous().view(torch.uint8).reshape(8,128),packed,scales.view(torch.uint8).reshape(8,32)),1)
  assert msg.shape==(8,1184)
  msg[:,1153]|=128
  return msg,eig
 def from_binary(self,raw):
  L=raw[:,:128].contiguous().view(torch.int8).float().reshape(8,32,4)/127.
  scale=raw[:,1152:].contiguous().view(torch.float16).float().abs().reshape(8,4,4)
  v=((raw[:,128:1152].to(torch.int32).unsqueeze(-1)>>self.bits)&1).float()*2.-1.
  coeff=v.reshape(8,4,4,512)*scale.unsqueeze(-1)
  return L@coeff.transpose(1,2).reshape(8,4,-1)
 def decode(self,data,check=False):
  indicator=(data[:,1153]&128)!=0
  # Do not reinterpret bytes from the inactive code as half-precision values.
  zeros=torch.zeros_like(data)
  y=self.from_binary(torch.where(indicator[:,None],data,zeros))
  x=self.pair.decode(torch.where(indicator[:,None],zeros,data),False)
  w=torch.where(indicator[:,None,None],y,x)
  if check:
   a=take(data)
   for n,f in enumerate(a):
    scales=f[1152:].copy().view('<f2').astype('f4')
    if f[1153]&128:
     v=f[:128].view('i1').reshape(32,4).astype('f4')/127.
     coeff=np.unpackbits(f[128:1152],bitorder='little').astype('f4')*2.-1.
     D=(coeff.reshape(4,4,512)*abs(scales.reshape(4,4,1))).transpose(1,0,2).reshape(4,-1)
    else:
     v=f[:128].copy().view('<f2').astype('f4').reshape(32,2)
     coeff=(f[128:1152,None]>>np.array([0,2,4,6],dtype='u1'))&3
     D=((coeff.astype('f4')*2.-3.).reshape(16,256)*scales[:,None]).reshape(2,-1)
    np.testing.assert_allclose(v@D,take(w[n]),atol=2e-7,rtol=3e-6)
  return w
 @torch.no_grad()
 def compress(self,z):
  fixed,_=self.pair.compress(z)
  extra,eig=self.to_binary(z)
  a=self.pair.decode(fixed,False)
  b=self.from_binary(extra)
  loss1=(z-a).square().sum((1,2));loss2=(z-b).square().sum((1,2))
  pick=loss2<loss1
  msg=torch.where(pick[:,None],extra,fixed)
  assert torch.equal((msg[:,1153]&128)!=0,pick)
  perf=take(torch.stack([loss1,loss2,torch.minimum(loss1,loss2),pick.float()],1))
  assert np.isfinite(perf).all() and np.all(perf[:,2]<=perf[:,0])
  self.trace.append(perf)
  e=np.where(perf[:,3]>0,eig[:,-4:].sum(1),eig[:,-2:].sum(1))
  return msg,float(e.sum())

tag='fedtwincast'
destination=DIR/'binary_frame'/SZ/TASK
marker=DIR/'rank_choice.json'
def codes():
 return {**book(),**{k:sha(S/k) for k in ['rankpush.py','rankscan.py','uplink.py','binary_frame.py','DUAL.txt']}}
def settings():
 memo=json.loads(marker.read_text())
 assert memo['scheme']==vars(cases()[memo['result']+'0'][0])
 for k,v in memo['codes'].items():assert codes()[k]==v
 assert len(memo['records'])==72 and 0<memo['bytes']<=3200
 frozen=json.loads(sealed().read_text())
 assert frozen['codes']==book() and frozen['scope']=='held'
 assert memo['scheme']==vars(Spectral(4,2,1.))
 return Spectral(2,2,1.),frozen['choice'][tag],1184
def art(mode,seed):return destination/mode/f'{seed}.npz'
def validate(mode,seed):
 p=art(mode,seed)
 if not p.with_suffix('.json').is_file():return False
 sel,idx,n=settings();q=json.loads(p.with_suffix('.json').read_text())
 assert q['sha']==sha(p) and q['seed']==seed and q['phase']==mode
 assert q['size']==SZ and q['task']==TASK and q['idx']==idx
 assert q['source']==codes() and q['choice']==sha(marker) and q['rate_lock']==sha(sealed())
 return True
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
 lr=PARS['rates'][tag][idx]
 com=RankPush(B,lr,sel)
 # 2 x 32 FP16 coordinates, 2 x 2048 indices, and 2 x 8 FP16 scales.
 low=com.code.low
 assert low.k==128 and low.bits==2 and low.step==4
 low.g=256
 low.amount=32*low.k//low.step+2*32*low.k//low.g
 com.code.amount=64*sel.k+low.amount
 assert com.code.amount==pbytes==128+1024+32
 com.code=BinaryChoice(com.code)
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
  if t%60==0:print('BINARY_PACKET',SZ,TASK,mode,seed,t,round(time.perf_counter()-tl,2),flush=True)
 assert np.array_equal(rates,ref['rates'])
 costs=np.cumsum(fees,0)
 assert np.array_equal(costs[:,[0,2,3,4,6,7]],ref['cost'][:,[0,2,3,4,6,7]])
 assert len(server)==len(com.comm)==360
 assert np.array_equal(costs[:,5],8*(1184+56)*np.arange(1,361))
 assert fees[-1][8]==19406 and costs[-1,8]==costs[-1,4]+360*19406-12*23
 assert costs[-1,8] < comm([sizebase(head),view.cost,SZ_AB],[],[])[4]+19440*360
 out=dict(ticks=ticks,valid=valid,vpred=np.asarray(vy,'u1'),vy=job.valid.y.astype('u1'),roster=job.roster,
    server=server,rates=rates,energy=com.metrics,diagnostic=com.code.trace,payload_bytes=pbytes,cost=costs,uplink=com.comm,wire=wire.hashes,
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
     rate_lock=sha(sealed()),choice=sha(marker),seconds=time.perf_counter()-tl,peak=torch.cuda.max_memory_reserved()))
 print('END_BINARY_PACKET',SZ,TASK,mode,seed,idx,pbytes,costs[-1,8],flush=True)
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
 print("END_ONE",SZ,TASK,args.phase,flush=True)
