"""Fixed-target panels. The radio returns a bit vector only after serialization.
Scalar rows use the paper's sign: loss(working) minus loss(original).
"""
from rules import *
import resource
def nonzero(x):return np.any(x,axis=(-3,-2,-1))
def hasher(v):return hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
def writer(p,**obj):
 tmp=p.with_suffix('.tmp')
 with tmp.open('wb') as f:np.savez_compressed(f,**obj)
 tmp.replace(p)
def serial(plan,t,frames,dec,which):
 label=list(map(int,dec.labels));codes=dec.codes[which]
 score=dec.scores[which]
 assert np.min(score)>-1e-9
 alt=update_gains(plan,dec.labels,dec.pair,codes)
 second=b.encode(alt,t)
 old0,new0=dual.fields(frames,second,label)
 on=dual.choose(label,old0,new0,score)
 radius=dual.book(len(label),int(0 in label)).radius
 lower=np.sort(score)[::-1][:radius].sum()
 value=score@on
 assert lower-1e-8<=value<=score.sum()+1e-8
 old,new,wire=dual.roundtrip(frames,second,label,on,t)
 assert sum(len(u)+28 for u in wire)==8432
 front=Packet.parse(old,t);back=Packet.parse(new,t)
 front.equal(plan,dec.labels)
 used=codes*on
 back.equal(update_gains(plan,dec.labels,dec.pair,used),dec.labels)
 return old,new,wire,used,on,(float(lower),float(value),float(score.sum()),float(radius))
def panel(job):
 seed,ident=job
 start=time.perf_counter()
 fixture=(TASK=='regression_only')
 groupdir=O/('dev_core' if fixture else 'main')
 groupdir.mkdir(exist_ok=True)
 name=f'{seed}_{ident:02d}'
 dest=groupdir/(name+'.npz');stamp=groupdir/(name+'.json')
 if stamp.is_file():
  assert json.loads(stamp.read_text())['sha']==pdigest(dest)
  return
 bank=b.bank(seed) if fixture else taskbank(seed)
 src=O/('10331' if fixture else f'plans_{seed}.npz')
 plans=load_plans(src)
 histfile=ROOT/f'comm/g{ident:02d}-n24.npz'
 recovered=ALL[np.load(histfile)['history'].T].astype('i4')
 _,series,names=links()
 flags=series[ident]
 assert recovered.shape==(24,13,10)
 n=24
 state=b.initial(n,bank)
 received=b.initial(n,bank)
 fork=b.initial(n,bank);tainted=np.zeros(n,bool)
 history=[];inputs=[];w=bank.weight
 totals=collections.Counter();parms=collections.Counter()
 tests=[];groups=[];opts=[];prices=[];caps=[];codes=[];align=[];rays=[]
 outcome=[];wirehash=[];cost=[];masks=[];wire_data=[];wbx=[]
 evt='t label subset reference baseline mean full single strict client witness max_delta score min_gain full_min_gain steps singleton_dense'
 for t,plan in enumerate(plans,1):
  tick=time.perf_counter();C=bank.C[t]
  frames=b.encode(plan,t);raw=Packet.parse(frames,t)
  base_msg=hashlib.sha256(b''.join(frames)).hexdigest()
  before=state
  sr=state[0]+RHO*state[1]
  if t>=14:
   # Here inputs consist of only the confirmation at 13 and later reported bitmaps, through t-1.
   observed=np.stack(inputs,axis=1)
   replay=reverse(history,observed,raw,C)
   p,inv,ix=replay
   assert np.array_equal(p.label[inv],state[2])
   split=time.perf_counter()
   d=Decision(plan,raw,replay,C,w,sr,None,prunecheck=t==14)
   end=time.perf_counter()
   totals.update(d.metrics)
   for key,val in d.stat.items():parms[key]=max(parms[key],float(val))
   groups.extend([[t]+g for g in d.hist])
   tests.extend([[t]+list(z) for z in d.events])
   code=np.zeros((5,12),'i4');code[:,d.labels]=d.codes;codes.append(code)
   fit=np.zeros((12,41,2),'u1');fit[d.labels]=d.edit;opts.append(fit)
   rays.append(d.rays.copy())
   merit=np.zeros((5,12),'f8');merit[:,d.labels]=d.scores;prices.append(merit)
   # Commit all five decisions before unsealing the actual bitmap.
   options=[serial(plan,t,frames,d,j) for j in range(len(RULES))]
   serialized=time.perf_counter()
   wirehash.append([hashlib.sha256(b''.join(o[2])).hexdigest() for o in options])
   caps.append([z[-1] for z in options])
   if t in (16,24):wire_data.append(np.stack([np.frombuffer(b''.join(z[2]),'u1') for z in options]))
  else:wirehash.append([base_msg]*5)
  mask=flags[:,t-1].copy();bits=mask@PH
  history.append(raw)
  if t<14:
   assert np.array_equal(mask,recovered[:,t-1])
   if t==13:inputs=list(recovered.transpose(1,0,2))
  else:inputs.append(mask)
  # Independent forward full-space reconstruction from the unmodified baseline wire.
  state=raw.forward(before,mask)
  oldrx=received
  received=run_states(frames,t,oldrx,mask,True)
  check=np.array([np.max(abs(x-y)) for x,y in zip(state,received)])
  assert np.max(check)<2e-9
  align.append(check)
  loss=wb(received[0]-C,w)
  if t<=13:
   fork=received
   continue
  # A single deliberate write-back per receiver. Later releases use the original gain.
  pred_bias=wb(fork[0]+RHO*fork[1]-oldrx[0]-RHO*oldrx[1],w)
  fork=run_states(frames,t,fork,mask,True)
  effect=wb(fork[0]-C,w)-loss
  switched=np.zeros(n,bool)
  rows=[];matches=[]
  for scheme,(old,new,wire,selected,on,bounds) in enumerate(options):
   byclient=d.k[inv]
   bycode=selected[byclient]
   # All reconstructions arrive through the real unpackers. The old branch is the
   # only writer. Cross-check the stored X,V,r arrays against the independent baseline.
   if scheme in (0,4):
    actual=run_states(old,t,oldrx,mask,True)
    for part,(left,right) in enumerate(zip(actual,received)):
     totals['state_compared_'+str(part)]+=n
     totals['unequal_state_'+str(part)]+=int(np.any((left!=right).reshape(n,-1),axis=1).sum())
     assert np.array_equal(left,right)
   work=run_states(new,t,oldrx,mask,False)[0]
   alters=nonzero(work-received[0])
   got=(bycode&bits)!=0
   assert np.all(~alters|got)
   dl=wb(work-C,w)-loss
   ideal=-d.ref.rows(inv).gain(mask,ALL[bycode])
   discrepancy=float(max(abs(dl-ideal)))
   parms['forward_work_delta']=max(parms['forward_work_delta'],discrepancy)
   assert discrepancy<2e-8
   if scheme==0:assert not alters.any()
   if scheme==4:
    if (dl>0).any():
     print('POSITIVE',seed,ident,t,dl.max(),flush=True)
     totals['raw_positive']+=int((dl>0).sum())
    switched=alters&~tainted
    fork[0][switched]=work[switched];tainted|=switched
   valid=(d.codes[scheme]>0)
   admitted=valid&on
   # Unsafe options marked by an exhaustive conditional witness before they met a real channel.
   danger=np.zeros(len(d.labels),'f8');worst=np.zeros(len(d.labels),'i4')
   for k,sel in enumerate(selected):
    if sel:
     value,u,m=max_mask(d.ref.rows(np.flatnonzero(d.k==k)),int(sel))
     danger[k]=-value;worst[k]=m
   rows.append(np.stack([loss,dl,ideal,alters,got,bycode,oldrx[2],bits,danger[byclient],worst[byclient]],axis=-1))
   matches.append([len(valid),valid.sum(),admitted.sum(),np.count_nonzero(bycode),got.sum(),alters.sum(),(dl>0).sum()])
  wbx.append(np.stack([pred_bias,effect,switched,tainted,wb(fork[0]-received[0],w)],-1))
  outcome.append(np.stack(rows));masks.append(matches)
  cost.append([split-tick,end-split,serialized-end,time.perf_counter()-serialized])
 writer(dest,events=np.asarray(tests,'f8').reshape(-1,len(evt.split())),groups=np.asarray(groups,'i4'),
   event_columns=evt,group_columns='t label multiplicity active '+' '.join(RULES),
   rays=rays,fit=opts,prices=prices,choice=codes,capacity=caps,
   outcome=outcome,outcome_columns='loss delta reference_delta changed hit selected label actual potential witness',
   fork=wbx,fork_columns='forecast_squared pre_write_delta first_write treated state_squared',
   masks=masks,mask_columns='groups passing included clients hits changed harmful',
   wire=np.array(wire_data,'u1'),wirehash=wirehash,check=align,stage=cost)
 summary=dict(task=TASK,seed=int(seed),link=str(names[ident]),panel=int(ident),sha=pdigest(dest),orig=pdigest(src),
  report=pdigest(histfile),rules=RULES,metrics={k:(int(v) if int(v)==v else float(v)) for k,v in totals.items()},
  worst=dict(parms),elapsed=time.perf_counter()-start,peak_kb=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
 dump(stamp,summary)
 print('PANEL',TASK,name,int(totals['matched_candidates']),totals['raw_positive'],round(summary['elapsed'],2),flush=True)
if __name__=='__main__':
 import multiprocessing as mp
 if TASK=='regression_only':panel((10331,int(sys.argv[1])))
 else:
  poolsize=int(sys.argv[1])
  nums=list(map(int,sys.argv[2:]))
  assert set(nums)<=set(NS)
  todo=list(itertools.product(nums,range(15)))
  with mp.get_context('fork').Pool(poolsize,maxtasksperchild=4) as pool:
   for _ in pool.imap_unordered(panel,todo):pass
  print('DONE',TASK,len(todo))
