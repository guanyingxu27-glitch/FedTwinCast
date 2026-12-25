from original import *
from closed import Packet,transform,fit_deploy,serial,wb,RHO
from broadcast import ALL,RULES
import iv, argparse
iv.install()
window=C/'analysis/masks360.npz'
assert sha(window)=='899234e5537f16aff6fd04b9ce2ef74d2a8fd32eb28af55c03182dec45d5b33b'
masks=loadz(window)
assert list(RULES)==['baseline','mean','full','singleton','fedtwincast']
schedule=list(filter(bins,range(361)))

def _diagnose(fn):
 from functools import wraps
 @wraps(fn)
 def checked(self,i):
  try:
   return fn(self,i)
  except Exception as error:
   try:
    import json, linecache, math, tempfile, time
    from pathlib import Path
    tb=error.__traceback__.tb_next
    state=tb.tb_frame.f_locals
    cause=tb
    while cause.tb_next is not None:
     cause=cause.tb_next
    line=linecache.getline(cause.tb_frame.f_code.co_filename,cause.tb_lineno).strip()
    event=dict(script='transfer',model=SZ if SZ in ('q15','q30') else None,
               task=TASK if TASK in ('massive','clinc','banking') else None,seed=int(self.seed),panel=int(i),probe=bool(getattr(self,'probe',False)),
               round=state.get('t'),time_ns=time.time_ns(),exception=type(error).__name__,
               line=tb.tb_lineno,origin_line=cause.tb_lineno,check='execution')
    if isinstance(error,AssertionError):
     event['check']='assertion'
     if line.startswith('assert np.all(z[4]<=z[0])'):
      event['check']='per_client_protection'
      delta=state['z'][4]-state['z'][0]
      peak=float(delta.max())
      event.update(violations=int((delta>0).sum()),max_increase=peak if math.isfinite(peak) else None)
     elif 'zip(after,direct)' in line or 'torch.equal(pt,unmodified)' in line:
      event['check']='cache_consistency'
     elif 'torch.equal(a,base)' in line or 'torch.equal(B1,B0)' in line:
      event['check']='training_consistency'
    text=json.dumps(event,sort_keys=True,allow_nan=False)
    folder=Path.cwd()/'failures'
    folder.mkdir(mode=0o700,exist_ok=True)
    if folder.resolve()!=folder:
     raise OSError('Invalid failure directory')
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=folder,prefix='transfer-',suffix='.json',delete=False) as report:
     report.write(text+'\n')
   except Exception:
    if hasattr(error,'add_note'):
     error.add_note('Could not save the failure record.')
   raise
 return checked

class Radio:
 def __init__(self,seed,probe):
  self.seed=seed;self.probe=probe;self.idx=0
  f=model_lock()
  self.trial='wirecheck' if probe else 'transfer'
  if not probe:
   self.locked=json.loads(f.read_text())
   assert self.locked['model']==SZ and self.locked['task']==TASK and self.locked['protocol']==sha(S/'protocol.json')
   self.idx=int(self.locked['picks']['fedtwincast'])
   match=result('select',self.seed,'fedtwincast',self.idx)
   assert sha(match)==self.locked['files'][match.name]
  self.d=Last(float(os.getenv('FRACTION','.143')))
  self.validation=Metrics(self.d,2);self.held=Metrics(self.d,3)
  self.cfg=prep_long(self.d,self.seed,360)
  self.roster=hashfields(*self.cfg[-1])
  if not probe:
   assert loadz(match)['roster']==self.roster
 def path(self,i):
  return C/'wire'/SZ/TASK/self.trial/f's{self.seed}_p{i:02d}.npz'
 @_diagnose
 def run(self,i):
  start=time.perf_counter()
  bank,A,B,head,(owner,active,batches)=self.cfg
  w=bank.weight
  file=self.path(i);seed=self.seed
  if file.with_suffix('.json').exists():
   manifest=json.loads(file.with_suffix('.json').read_text())
   assert manifest['sha']==sha(file) and manifest['idx']==self.idx
   return
  file.parent.mkdir(exist_ok=True,parents=True)
  ack=masks['feedback'][i]
  actual=masks['observed'][i].astype('i4')
  recovered=ALL[masks['history'][i].T].astype('i4')
  assert np.array_equal(recovered,actual[:,:13])
  rates=np.array([REF_RATES['fedtwincast']*MUL[self.idx]*sched(t,'decay') for t in range(1,361)])
  server=Server(B,rates[0]);baseline=Server(B,rates[0]);past=b.History(bank,b.CFG,masks['prior'])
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
   server.opt.param_groups[0]['lr']=float(rates[t-1])
   baseline.opt.param_groups[0]['lr']=float(rates[t-1])
   context=tuple(self.d.context(v.ravel()) for v in items)
   unmodified=gpu32(bank.decode(direct[0][idx]))
   pt=gpu32(bank.decode(state[0][idx]))
   assert torch.equal(pt,unmodified)
   a=train_local(self.d,A,head,pt,items,context)
   base=train_local(self.d,A,head,unmodified,items,context)
   assert torch.equal(a,base)
   B1=server.push(a);B0=baseline.push(base)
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
  out=dict(model=SZ,task=TASK,seed=seed,idx=self.idx,lr=rates,panel=i,hardware=masks['hardware'][i],method=RULES,mode=self.trial,
      active=active,roster=self.roster,ticks=schedule,loss=losses,valid=vt,test=tst,ty=self.held.y.astype('u1'),vy=self.validation.y.astype('u1'),
      tpred=np.asarray(tlabels,'u1'),vpred=np.asarray(yt,'u1'),last=last_pred.astype('u1'),unresolved=unresolved,wire=wire,
      target=hashes,feedback=ack,on=retained)
  tmp=file.with_suffix('.stage')
  with tmp.open('wb') as f:np.savez_compressed(f,**out)
  tmp.replace(file)
  stamp(file.with_suffix('.json'),dict(size=SZ,task=TASK,seed=seed,idx=self.idx,panel=i,rounds=360,sha=sha(file),protocol=sha(S/'protocol.json'),
     rate_lock=sha(model_lock()) if not self.probe else None,mask_source=sha(window),script=sha(Path(__file__)),seconds=time.perf_counter()-start,
     phase=self.trial,peak=torch.cuda.max_memory_allocated()))
  print('COMPLETE_RADIO',self.trial,SZ,TASK,seed,i,time.perf_counter()-start,flush=True)
if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('seed',type=int,choices=SEEDS);parser.add_argument('links',type=int,nargs='+')
 parser.add_argument('--probe',action='store_true')
 args=parser.parse_args()
 radio=Radio(args.seed,args.probe)
 for i in args.links:
  assert 0<=i<15
  radio.run(i)
