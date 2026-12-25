from review_equal import *
import review_equal as eqrun,hashlib
import closed as receiver
protocol=S/'review_noack_plan.json'
opt=json.loads(protocol.read_text());ident=sha(Path(__file__))
assert sha(plan).startswith(opt['parent_protocol']) and sha(S/'review_equal.py').startswith(opt['training_module'])
assert opt['seeds']==SEEDS and TASK in opt['tasks'] and SZ in opt['models']
top=Path('/dev/shm/ftc-review-r1/noack')/SZ/TASK
class Control:
 def __init__(self,bank,prior):
  self.bank=bank
  self.t=0;self.state=b.initial(24,bank)
  self.open=b.History(bank,b.CFG,prior)
  self.seq=[]
 def update(self,goal):
  self.t+=1
  C=receiver.transform(self.bank,goal)
  plan0=self.open.release(C,False);self.open.observe(None)
  raw=b.encode(plan0,self.t)
  assert sum(28+len(a)for a in raw)==8432
  self.seq.append(hashlib.sha256(b''.join(raw)).hexdigest())
  packet=receiver.Packet.parse(raw,self.t)
  mask=np.ones((24,10),'i4')
  self.state=packet.forward(self.state,mask)
  assert all(np.all(x==x[0]) for x in self.state)
  return self.state[0],C


def _diagnose(fn):
 from functools import wraps
 @wraps(fn)
 def checked(d,sd,alias,out):
  try:
   return fn(d,sd,alias,out)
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
    event=dict(script='review_noack',model=SZ if SZ in ('q15','q30') else None,
               task=TASK if TASK in ('massive','clinc','banking') else None,seed=int(sd),method=alias if alias in ('fedtwincast','low','shaped') else None,
               round=state.get('t'),time_ns=time.time_ns(),exception=type(error).__name__,
               line=tb.tb_lineno,origin_line=cause.tb_lineno,check='execution')
    if isinstance(error,AssertionError):
     event['check']='assertion'
     if line.startswith('assert np.all(loss0>=loss1)'):
      event['check']='loss_consistency'
      delta=state['loss1']-state['loss0']
      peak=float(delta.max())
      if peak>0:
       event['check']='per_client_protection'
      event.update(violations=int((delta>0).sum()),max_increase=peak if math.isfinite(peak) else None)
     elif 'zip(other.state,twin.state)' in line or 'for x in self.state' in line:
      event['check']='cache_consistency'
     elif 'np.array_equal(saved,orig)' in line:
      event['check']='decoded_state_consistency'
    text=json.dumps(event,sort_keys=True,allow_nan=False)
    folder=Path.cwd()/'failures'
    folder.mkdir(mode=0o700,exist_ok=True)
    if folder.resolve()!=folder:
     raise OSError('Invalid failure directory')
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=folder,prefix='review_noack-',suffix='.json',delete=False) as report:
     report.write(text+'\n')
   except Exception:
    if hasattr(error,'add_note'):
     error.add_note('Could not save the failure record.')
   raise
 return checked

@_diagnose
def experiment(d,sd,alias,out):
 torch.cuda.reset_peak_memory_stats();start=clock()
 eqrun.key=(SZ,TASK,sd,alias);zero_audit.clear();subnormal_audit.clear();fp_events.clear()
 n=opt['base_rounds'];lr0=selected(alias)
 comp=alias in ('low','shaped')
 view=Joint(d,sd,Branch(*PARS['branch']),True)
 test=Record(d,3,True)
 nup=2560 if comp else SZ_B
 masks=np.ones((24,n,10),'i4')
 fee=np.r_[payload(masks[:,:24]),np.full(n-24,24*41+40+30)]
 unit=comm([],8*[nup],[8432],0,True)
 extra=int(fee.sum()//unit[-1]);rem=int(fee.sum()%unit[-1])
 assert len(fee)==360 and fee.sum()==379164 and extra==(12 if comp else 0)
 bank,A,B,head,(owner,active,batches)=prep_long(d,sd,n+extra)
 view.demo(A,B,head)
 init=[sizebase(head),view.cost,8*32*33//2]
 if comp:
  desc=so.spectrum(d,SimpleNamespace(dev={'phi':view.dev['phi']})) if alias=='shaped' else (None,None)
  server=so.Shaped(B,lr0,so.Spectral(4,2,1.),so.options()['soft'if alias=='shaped' else 'ce'],desc)
  server.code.low.encode=defined_zero.__get__(server.code.low)
  assert server.code.amount==nup
 else:server=Server(B,lr0)
 prior=b.smooth_prior(np.full((24,400),10,'i4'))
 assert np.all(prior[1:]==prior[1])
 def pri(k):return np.concatenate([prior,np.repeat(prior[-1:],k-24,axis=0)])
 bank=view.calibration(bank,A,B,head)
 twin=Causal(bank,pri(n),masks)
 other=Control(bank,pri(n+extra))
 table=[];table0=[];sig=[];rates=[];paired=[];decis=[];gaps=[]
 def score(mat):
  val,p,loss=test.evaluate(view,A,mat,head,None)
  return val,p.astype('u1'),loss
 def decoded(x):return gpu32(bank.decode(x))
 def record(t,w,o):
  a,p,_=score(w);a0,p0,_=score(o)
  if t<14:assert np.array_equal(p,p0) and np.array_equal(a,a0)
  paired.append([t,a,a0,p,p0])
 record(0,B,B)
 for t,(ix,items) in enumerate(zip(active,batches),1):
  eqrun.turn=t
  rate=lr0*sched(t,'decay');rates.append(rate)
  if not comp:server.opt.param_groups[0]['lr']=rate
  pt=decoded(other.state[0][ix])if t>1 else B.repeat(8,1,1)
  update=view.local(A,head,pt,items)
  goal=server.push(rate,update,ix) if comp else server.push(update)
  sig.append(hasher(take(goal)))
  orig,C=other.update(goal)
  if t<=n:
   saved,work=twin.send(goal)
   assert len(other.state)==len(twin.state) and all(np.array_equal(x,y)for x,y in zip(other.state,twin.state))
   assert np.array_equal(saved,orig) and np.all(work==work[0])
   if t<14:assert other.seq[-1]==twin.hashes[-1]
   loss0,loss1=(receiver.wb(u-C,bank.weight) for u in [orig,work])
   assert np.all(loss0>=loss1) and np.all(loss0==loss0[0]) and np.all(loss1==loss1[0])
   gaps.append([loss0[0],loss1[0]])
   decis.append(hashfields(*other.state))
   table.append(comm(init if t==1 else [],8*[nup],[8432],int(fee[t-1]),True))
   if bins(t):record(t,decoded(work[0]),decoded(orig[0]))
  table0.append(comm(init if t==1 else [],8*[nup],[8432],0,True))
  if t in (90,180,270,360):print('CHECK',SZ,TASK,alias,sd,t,round(clock()-start,1),flush=True)
 final,q,_=score(decoded(other.state[0][0]))
 z=np.cumsum(table,axis=0);u=np.cumsum(table0,axis=0)
 assert len(z)==n and len(u)==n+extra and z[-1,-1]-u[-1,-1]==rem and rem<unit[-1]
 assert np.array_equal(u[:n,[0,1,2,4,5,6]],z[:n,[0,1,2,4,5,6]]) and np.all(u[:,[3,7]]==0)
 assert np.array_equal(z[:,3],z[:,7]) and np.array_equal(z[:,8]-u[:n,8],z[:,7])
 assert len(paired)==66 and paired[-1][0]==360
 if not extra:assert np.array_equal(q,paired[-1][4])
 write=dict(ticks=[v[0] for v in paired],test=[v[1]for v in paired],original=[v[2]for v in paired],tpred=[v[3]for v in paired],
    baseline=[v[4]for v in paired],ty=test.y.astype('u1'),noack_final=final,noack_pred=q,
    readout=view.fitref,server=sig,wire=twin.hashes,alternate=other.seq,rates=rates,states=decis,
    roster=hashfields(owner,active[:n],batches[:n]),continuation=hashfields(owner,active,batches),cost=z,
    cost0=u,errors=gaps,sensitivity=bank.weight,effects=twin.present,
    small_groups=np.asarray(subnormal_audit,dtype='f8').reshape(-1,4),zero_groups=np.asarray(zero_audit,dtype='i8').reshape(-1,2))
 if comp:write['uplink']=server.comm
 tmp=out.with_suffix('.stage')
 with tmp.open('wb')as f:np.savez_compressed(f,**write)
 tmp.replace(out)
 stamp(out.with_suffix('.json'),dict(study=sha(protocol),plan=sha(plan),selection=sha(choices),sha=sha(out),size=SZ,task=TASK,seed=sd,
    method=alias,rate=lr0,rounds=n,extra=extra,rem=rem,seconds=clock()-start,peak=torch.cuda.max_memory_allocated(),
    codes={**book(),**{p:sha(S/p) for p in ['shapeopt.py','rankpush.py','review_equal.py']},Path(__file__).name:ident}))
 print('PAIRED',SZ,TASK,alias,sd,n,extra,rem,round(clock()-start,1),flush=True)
def done(p):
 q=p.with_suffix('.json')
 if not q.is_file():return False
 r=json.loads(q.read_text());assert sha(p)==r['sha'] and r['study']==sha(protocol) and r['codes'][Path(__file__).name]==ident
 return True
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
 p.add_argument('--methods',choices=opt['methods'],nargs='+',default=opt['methods'])
 a=p.parse_args()
 assert set(a.seeds)<=set(SEEDS)
 d=None;top.mkdir(parents=True,exist_ok=True)
 for sd in a.seeds:
  for m in a.methods:
   out=top/f'{sd}_{m}.npz'
   if done(out):continue
   with out.with_suffix('.lock').open('a')as fd:
    try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:continue
    if done(out):continue
    if d is None:d=Last(float(os.getenv('FRACTION','.145')))
    experiment(d,sd,m,out)
    gc.collect();torch.cuda.empty_cache()
 print('DONE_PAIRED',SZ,TASK,flush=True)
