"""Apply matched delivery policies to reliable Full B releases ending at the locked cohort horizon.
All nine matched controls use the same original target and link realization for each release.
"""
from original import *
import iv, fcntl,copy
from broadcast import ALL,orig,links,pre_prior,Packet,wb,RHO
from closed import transform,fit_deploy,serial
from delivery import Down, LINKS
from cellular import paired_work,local_bytes
iv.install()
protocolpath=S/'endpoint.json'
group=['baseline','mean','full','singleton','fedtwincast','local_projection',*LINKS]
assert group==json.loads(protocolpath.read_text())['groups']
def build(seed,d,evalset,n,phase):
 test=phase=='direct'
 if test:
  idx=int(control['right']['idx'])
 else:
  lock=json.loads(model_lock().read_text())
  idx=lock['picks']['right']
  assert phase.startswith('confirm')
 ptr=result(phase,seed,'right',idx)
 note=json.loads(ptr.with_suffix('.json').read_text())
 assert sha(ptr)==note['sha'] and note['rounds']>=n and note['method']=='right'
 if not test:assert note['confirm_lock']==sha(model_lock())
 run=loadz(ptr)
 assert np.array_equal(run['ty'],evalset.y)
 model,A,B,head,(owner,teams,places)=prep_long(d,seed,n)
 assert np.array_equal(places,run['batches'][:n]) and np.array_equal(teams,run['active'][:n])
 bank=copy.deepcopy(model)
 releases=((np.arange(1,25)*n+23)//24).astype('i4')
 assert releases[-1]==n and np.all(np.diff(releases)>0)
 ref=Server(B,note['rate']);prev=B;cc=0
 held=[];hashes=[]
 for t,ix in enumerate(places,1):
  ref.opt.param_groups[0]['lr']=float(run['rates'][t-1])
  pt=prev.repeat(8,1,1)
  u=train_local(d,A,head,pt,ix)
  prev=ref.push(u);sg=hasher(take(prev))
  assert sg==run['server'][t-1],(t,sg,run['server'][t-1])
  if t==releases[cc]:
   cc+=1; hashes.append(sg)
   bank.C[cc]=transform(bank,prev)
   assert np.array_equal(take(prev),bank.decode(bank.C[cc]).astype('f'))
   pr=evalset.scores(A,prev,head).astype('u1')
   if 'dense' in run: assert np.array_equal(pr,run['dense'][t])
   if t==n: assert np.array_equal(pr,run['tpred'][list(run['ticks']).index(t)])
   held.append(pr)
 assert cc==24 and bank.C.shape==(25,8,32,256)
 return bank,A,head,held,releases,hashes,idx,note['sha']
def digest_bits(bits):return hashlib.sha256(b''.join(bits)).hexdigest()
def testpanel(ti,model,plan,ref,evalset,A,head,receipts,cells):
 w=model.weight;ctrl=ti>=15;k=ti-15 if ctrl else ti
 observed=receipts[k] if not ctrl else cells['mask'][k,0].astype('i4')
 rsf,tqf=cells['mask'][k,1:] if ctrl else (observed,observed)
 assert observed.shape==rsf.shape==tqf.shape==(24,24,10)
 amt=payload(observed)
 assert amt.max()<=1152
 recsrc=R/('comm/'+('c' if ctrl else 'g')+f'{k:02d}-n24.npz')
 recovered=ALL[np.load(recsrc)['history'].T].astype('i4')
 assert np.array_equal(recovered,observed[:,:13])
 history=[];notes=[];state=b.initial(24,model);reference=b.initial(24,model)
 losses=[];wire=[];cases=[];unresolved=[]
 for t,(other,states) in enumerate(zip(plan,ref.stream(rsf,tqf)),1):
  pos,comp,stat=states
  assert pos==t
  target=model.C[t]; msg=b.encode(other,t); packet=Packet.parse(msg,t)
  assert sum(len(x)+28 for x in msg)==8432
  labels,codes=local_bytes(msg,target,t)
  chosen=np.zeros((5,12),'i4');plans=[None]*5;sigs=[digest_bits(msg)]*5
  old=packet
  if t>=14:
   obs=np.stack(notes,axis=1); assert len(history)==obs.shape[1]==t-1
   z=fit_deploy(other,history,packet,obs,target,w,state[0]+RHO*state[1])
   unresolved.append(int(z.metrics['unresolved_selected_groups']))
   for j in range(1,5):
    orig0,alt,frames,enabled,_,_=serial(other,t,msg,z,j)
    assert sum(len(x)+28 for x in frames)==8432
    chosen[j,z.labels]=enabled
    plans[j]=Packet.parse(alt,t)
    if j==4:old=Packet.parse(orig0,t)
    sigs[j]=digest_bits(frames)
  # The other schemes have their own preregistered masks and receive no input from these choices.
  actual=observed[:,t-1]
  history.append(packet)
  if t==13:notes=list(recovered.transpose(1,0,2))
  elif t>13:notes.append(actual)
  reference=packet.forward(reference,actual)
  after=old.forward(state,actual)
  assert all(np.array_equal(x,y) for x,y in zip(reference,after))
  local,_,_=paired_work(after[0],labels,codes,actual,model,target)
  compare=[after[0] if plans[j] is None else plans[j].forward(state,actual)[0] for j in range(5)]
  compare.extend([local,*comp])
  errs=np.stack([wb(x-target,w) for x in compare])
  assert errs.shape==(9,24) and np.isfinite(errs).all() and np.all(errs[4]<=errs[0])
  losses.append(errs);wire.append(sigs);cases.append(chosen);state=after
 assert len(losses)==24 and not sum(unresolved)
 score=np.stack([evalset.scores(A,gpu32(model.decode(x)),head) for x in compare]).astype('u1')
 return np.stack(losses),score,np.asarray(wire),np.stack(cases),np.stack([observed,rsf,tqf]).astype('u1'),amt
def execute(d,evalset,seed,n,stage):
 start=time.perf_counter()
 probe=stage=='direct'
 place=C/'analysis'/('endpoint_probe' if probe else 'endpoint')/SZ/TASK
 place.mkdir(parents=True,exist_ok=True)
 out=place/f'{seed}.npz';note=out.with_suffix('.json')
 if note.exists():
  meta=json.loads(note.read_text())
  assert sha(out)==meta['sha'] and n==meta['rounds'] and stage==meta['source_stage'] and meta['policy']==sha(protocolpath)
  return
 bank,A,head,oracle,ticks,hashes,idx,source=build(seed,d,evalset,n,stage)
 ref=Down(bank);train,flags,_=links()
 prior=pre_prior(train);plans=orig(bank,prior)
 cells=b.load(R/'cell/radio.npz')
 lens=np.array([[list(map(len,tx)) for tx in txs] for txs in ref.wire])+28
 assert (lens.sum(-1)==np.array([9584,9584,9264])).all()
 print('TARGETS_MATCH',SZ,TASK,seed,n,round(time.perf_counter()-start,1),flush=True)
 rows=[]
 for ti in ([0,15] if probe else range(33)):
  plan=plans if ti<15 else orig(bank,cells['prior'][ti-15])
  rec=testpanel(ti,bank,plan,ref,evalset,A,head,flags,cells)
  rows.append(rec)
  if ti%5==0:print('PROGRESS',seed,ti,round(time.perf_counter()-start,1),flush=True)
 loss,pred,wire,used,masks,ack=[np.stack(x) for x in zip(*rows)]
 tmp=out.with_suffix('.stage')
 with tmp.open('xb') as f:
  np.savez_compressed(f,methods=group,ticks=ticks,target_sha=hashes,oracle=oracle,hardware=links()[2],deadline=cells['deadline'],
   y=evalset.y.astype('u1'),loss=loss,pred=pred,wire=wire,codes=used,masks=masks,ack=ack,per_packet=lens)
 tmp.replace(out)
 stamp(note,dict(model=SZ,task=TASK,seed=seed,idx=idx,rounds=n,sha=sha(out),policy=sha(protocolpath),source=source,source_stage=stage,
   lock=sha(model_lock()) if not probe else None,code=sha(Path(__file__)),seconds=time.perf_counter()-start,common=ref.transcript.hexdigest()))
 print('DONE_ENDPOINT',SZ,TASK,seed,n,round(time.perf_counter()-start,1),dict(iv.stats),flush=True)
if __name__=='__main__':
 stage=sys.argv[1];n=int(sys.argv[2]);ids=list(map(int,sys.argv[3:])) or SEEDS
 assert n>=360 and n%60==0 and all(k in SEEDS for k in ids)
 d=Last(.145);ev=Metrics(d,3)
 for seed in ids:
  with (C/'aux'/('endctrl_'+SZ+'_'+TASK+'_'+str(seed)+'.lock')).open('a') as fd:
   fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
   execute(d,ev,seed,n,stage)
