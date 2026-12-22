"""Transfer of the validation-locked two-packet preconditioned optimizer under observed losses. Low-rank residuals remain at each sender. Decisions are committed
before current reception is revealed. Compare true decoded weights under paired 
link traces; all five branches use the identical persistent training state.
"""
from viewtrain import *
from closed import Packet,transform,fit_deploy,serial,wb,RHO
from broadcast import ALL,RULES
import iv, argparse
window=C/'analysis/masks360.npz'
assert sha(window)=='899234e5537f16aff6fd04b9ce2ef74d2a8fd32eb28af55c03182dec45d5b33b'
masks=loadz(window)
assert list(RULES)==['baseline','mean','full','singleton','fedtwincast']
schedule=list(filter(bins,range(361)))
class Panel(Held):
 def __init__(self,d,role,view):
  self.view=view
  super().__init__(d,role)
  ids=np.flatnonzero(d.meta[:,1]==role)
  m=(len(ids)+23)//24
  j=np.resize(np.random.default_rng(1789).permutation(len(ids)),m*24).reshape(m,24).T
  for k,c in enumerate(self.ctxs):
   ix=ids[j[:,16*k:16*k+16].ravel()]
   c['index']=ix
   assert np.array_equal(take(c['y']),d.meta[ix,3])
 @torch.no_grad()
 def results(self,a,bt,head):
  y=[];loss=[]
  for c in self.ctxs:
   p=self.view.logits(self.d,c,a,bt,head)
   y.append(p.argmax(1).view(24,-1))
   loss.append(F.cross_entropy(p,c['y'],reduction='none').view(24,-1))
  out=take(torch.cat(y,1).flatten())[self.back].astype('i2')
  ce=take(torch.cat(loss,1).flatten())[self.back].astype('f8')
  assert np.isfinite(ce).all()
  return np.r_[confusion(self.y,out,self.k),ce.mean()],out,ce
 def scores(self,a,b,head):
  return self.results(a,b,head)[1]
os.environ['TMC_ARM']='shaped'
from packetshape import settings,so,marker,codes,art,validate,rate,which,rule
class Radio:
 def __init__(self,seed):
  self.seed=seed
  self.trial='shaped_radio'
  assert validate('held',seed)
  self.frame,number,self.amount=settings()
  self.lock_upload=sha(art('held',seed))
  self.locked=json.loads(sealed().read_text())
  assert self.locked['codes']==book()
  self.idx=number
  assert number==int(rule[-1]) and which=='soft' and rule==('soft0' if SZ=='q30' and TASK=='banking' else 'soft1')
  assert (self.idx,rate) in [(1,.012),(0,.004)]
  match=pth('val',self.seed,'fedtwincast',0)
  assert sha(match)==self.locked['files'][match.name]
  self.first=loadz(art('held',seed))
  self.d=Last(float(os.getenv('FRACTION','.145')))
  self.view=Joint(self.d,seed,Branch(*PARS['branch']),True)
  self.spectrum=so.spectrum(self.d,self.view)
  self.validation=Panel(self.d,2,self.view);self.held=Panel(self.d,3,self.view)
  cfg=prep_long(self.d,self.seed,360)
  bank=self.view.calibration(*cfg[:4])
  self.cfg=(bank,*cfg[1:])
  self.roster=hashfields(*self.cfg[-1])
  m=loadz(match)
  assert m['roster']==self.roster and np.array_equal(m['sensitivity'],bank.weight)
 def path(self,i):
  return DIR/self.trial/SZ/TASK/f's{self.seed}_p{i:02d}.npz'
 def run(self,i):
  start=time.perf_counter()
  bank,A,B,head,(owner,active,batches)=self.cfg
  w=bank.weight
  file=self.path(i);seed=self.seed
  if file.with_suffix('.json').exists():
   manifest=json.loads(file.with_suffix('.json').read_text())
   assert manifest['sha']==sha(file) and manifest['idx']==self.idx and manifest['rate_lock']==sha(sealed()) and manifest['script']==sha(Path(__file__))
   assert manifest['choice']==sha(marker) and manifest['source']==codes() and manifest['reference']==self.lock_upload
   return
  file.parent.mkdir(exist_ok=True,parents=True)
  ack=masks['feedback'][i]
  actual=masks['observed'][i].astype('i4')
  recovered=ALL[masks['history'][i].T].astype('i4')
  assert np.array_equal(recovered,actual[:,:13])
  rates=np.array([rate*sched(t,'decay') for t in range(1,361)])
  server=so.Shaped(B,rate,self.frame,so.options()[which],self.spectrum)
  baseline=so.Shaped(B,rate,self.frame,so.options()[which],self.spectrum)
  assert server.code.amount==self.amount==baseline.code.amount
  assert np.array_equal(self.first['rates'],rates)
  past=b.History(bank,b.CFG,masks['prior'])
  state=b.initial(24,bank);direct=b.initial(24,bank)
  wire=[];retained=[];hashes=[]
  seen=[];history=[];unresolved=[];losses=[]
  vt=[];yt=[];tst=[];tlabels=[]
  def score(states):
   v0=[];v1=[];s0=[];s1=[]
   for k in (0,4):
    Bp=gpu32(bank.decode(states[k]))
    g,p,l=self.validation.results(A,Bp,head)
    y,z,a=self.held.results(A,Bp,head)
    s0.append(g);s1.append(y);v0.append(p);v1.append(z)
   vt.append(s0);tst.append(s1);yt.append(v0);tlabels.append(v1)
  score([state[0]]*5)
  for t,(idx,items) in enumerate(zip(active,batches),1):
   unmodified=gpu32(bank.decode(direct[0][idx]))
   pt=gpu32(bank.decode(state[0][idx]))
   assert torch.equal(pt,unmodified)
   a=self.view.local(A,head,pt,items)
   base=self.view.local(A,head,unmodified,items)
   assert torch.equal(a,base)
   B1=server.push(rates[t-1],a,idx);B0=baseline.push(rates[t-1],base,idx)
   assert server.comm[-1]==baseline.comm[-1]
   if t==1:
    assert self.first['uplink'][0]==server.comm[0]
    assert self.first['server'][0]==hasher(take(B1))
   assert torch.equal(B1,B0)
   hashes.append([hasher(take(B0)),hasher(take(B1))])
   target=transform(bank,B1)
   plan=past.release(target,False);past.observe(None)
   msg=b.encode(plan,t);old=Packet.parse(msg,t)
   selected=[None]*5;protocols=[None]*5;choices=np.zeros((5,12),'i4')
   if t>=14:
    obs=np.stack(seen,axis=1)
    assert len(history)==obs.shape[1]==t-1
    x=fit_deploy(plan,history,old,obs,target,w,state[0]+RHO*state[1])
    unresolved.append(int(x.metrics['unresolved_selected_groups']))
    for k in (1,2,3,4):
     start0,alt,bits,picks,present,_=serial(plan,t,msg,x,k)
     selected[k]=Packet.parse(alt,t)
     protocols[k]=bits
     choices[k,x.labels]=picks
     assert sum(len(u)+28 for u in bits)==8432
     if k==4:basepkt=Packet.parse(start0,t)
   else:basepkt=old;unresolved.append(0)
   # Current observations enter only after the fits and wire choices are committed.
   history.append(old)
   mask=actual[:,t-1]
   if t==13:seen=list(recovered.transpose(1,0,2))
   if t>13:seen.append(mask)
   direct=old.forward(direct,mask)
   after=basepkt.forward(state,mask)
   assert all(np.array_equal(x,y) for x,y in zip(after,direct))
   work=[direct[0] if selected[k] is None else selected[k].forward(state,mask)[0] for k in range(5)]
   state=after
   z=np.stack([wb(u-target,w) for u in work])
   assert z.shape==(5,24) and np.isfinite(z).all()
   assert np.all(z[4]<=z[0]),(i,t,float(np.max(z[4]-z[0])))
   losses.append(z)
   digest=lambda p:hashlib.sha256(b''.join(p)).hexdigest()
   wire.append([digest(p or msg) for p in protocols])
   retained.append(choices)
   if bins(t):score(work)
   if t%30==0:
    print('LINK',self.trial,SZ,TASK,seed,i,t,round(time.perf_counter()-start,1),dict(iv.stats),flush=True)
  assert not sum(unresolved)
  last_pred=np.stack([self.held.scores(A,gpu32(bank.decode(x)),head) for x in work])
  assert np.array_equal(last_pred[[0,4]],tlabels[-1])
  assert len(server.comm)==360 and np.isfinite(server.metrics).all()
  assert np.array_equal(server.metrics,baseline.metrics)
  assert torch.equal(server.res,baseline.res)
  out=dict(uplink=server.comm,payload_bytes=self.amount,energy=server.metrics,model=SZ,task=TASK,seed=seed,idx=self.idx,lr=rates,panel=i,hardware=masks['hardware'][i],method=RULES,mode=self.trial,
      active=active,roster=self.roster,ticks=schedule,loss=losses,valid=vt,test=tst,ty=self.held.y.astype('u1'),vy=self.validation.y.astype('u1'),
      tpred=np.asarray(tlabels,'u1'),vpred=np.asarray(yt,'u1'),last=last_pred.astype('u1'),unresolved=unresolved,wire=wire,
      target=hashes,feedback=ack,on=retained)
  tmp=file.with_suffix('.stage')
  with tmp.open('wb') as f:np.savez_compressed(f,**out)
  tmp.replace(file)
  stamp(file.with_suffix('.json'),dict(size=SZ,task=TASK,seed=seed,idx=self.idx,panel=i,rounds=360,sha=sha(file),protocol=sha(S/'protocol.json'),
     choice=sha(marker),rule=rule,rate=rate,source=codes(),reference=self.lock_upload,rate_lock=sha(sealed()),mask_source=sha(window),script=sha(Path(__file__)),seconds=time.perf_counter()-start,
     phase=self.trial,peak=torch.cuda.max_memory_allocated()))
  print('COMPLETE_RADIO',self.trial,SZ,TASK,seed,i,time.perf_counter()-start,flush=True)
if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('seed',type=int,choices=SEEDS);parser.add_argument('links',type=int,nargs='+')
 args=parser.parse_args()
 radio=Radio(args.seed)
 for i in args.links:
  assert 0<=i<15
  radio.run(i)
