"""CellReplay matched-budget fixed releases. Save the actual source datagrams,
selected codes and per-update errors. Raw input hashes and feedback are kept separately."""
from delivery import *
import local_projection as lp
from collections import Counter
import multiprocessing as mp
def decodewire(blob):
 out=[];start=0
 for k in PAID:
  end=start+28+192*k
  out.append(bytes(blob[start:end]));start=end
 assert start==len(blob)
 return out
def ordinary_frame(raw,t):
 # Check archive reconstruction.
 return Packet.parse(decodewire(raw),t)
def local_bytes(frames,C,t):
 codes,_=lp.make_codes(lp.grouped(frames,t),C)
 offered=[lp.embed(p,t,j,codes) for j,p in enumerate(frames,1)]
 old,_,scalars=lp.receive(offered,t)
 assert old==frames and scalars==codes and sum(map(len,offered))+280==8432
 return lp.grouped(old,t),scalars
def paired_work(y,groups,codes,actual,bank,C):
 loc,floor,offers,changes=lp.sweep(y,groups,codes,actual,bank.weight)
 improvement=wb(y-C,bank.weight)-wb(loc-C,bank.weight)
 assert np.min(improvement-floor)>-1.e-8
 return loc,offers,changes
def cell_case(job):
 seed,panel=job
 folder=O/'cell';folder.mkdir(exist_ok=True)
 path=folder/f'{seed}_{panel:02d}.npz';stamp=path.with_suffix('.json')
 if stamp.exists():
  assert pdigest(path)==json.loads(stamp.read_text())['sha']
  return
 clock=time.perf_counter()
 bank=taskbank(seed);w=bank.weight
 radio=b.load(ROOT/'cell/radio.npz')
 mask=radio['mask'][panel,0].astype('i4')
 historyfile=ROOT/f'comm/c{panel:02d}-n24.npz'
 recovered=ALL[np.load(historyfile)['history'].T].astype('i4')
 assert np.array_equal(recovered,mask[:,:13])
 plans=orig(bank,radio['prior'][panel])
 st=b.initial(24,bank);pkt=[];observed=[];measure=[]
 fit=[];code=[];wire=[];wire1=[];qs=[];stats=[];details=[];groupsummary=[];validation=Counter()
 for t,plan in enumerate(plans,1):
  frames=b.encode(plan,t);C=bank.C[t]
  raw=Packet.parse(frames,t)
  wire.append(np.frombuffer(b''.join(frames),'u1'))
  groups,info=local_bytes(frames,C,t)
  if t>=14:
   history=np.stack(observed,1)
   replay=reverse(pkt,history,raw,C)
   d=Decision(plan,raw,replay,C,w,st[0]+RHO*st[1],None)
   validation.update(d.metrics)
   pairs=np.zeros((12,41,2),'u1');pairs[d.labels]=d.edit
   fit.append(pairs)
   applied=np.zeros((5,12),'i4')
   opts=[serial(plan,t,frames,d,u) for u in range(5)]
   for no,el in enumerate(opts):applied[no,d.labels]=el[3]
   code.append(applied)
   if t in REPORT_V:wire1.append(np.stack([np.frombuffer(b''.join(o[2]),'u1') for o in opts]))
   # Store nonempty groups and their pre-selection candidates to permit a fixed-candidate permutation audit.
   groupsummary.extend([[t]+g for g in d.hist])
  # Trial decisions are sealed. Only now the receiver obtains the next bitmap.
  actual=mask[:,t-1]
  before=st
  st=raw.forward(st,actual);pkt.append(raw)
  if t==13:observed=list(recovered.transpose(1,0,2))
  elif t>13:observed.append(actual)
  loc,offers,steps=paired_work(st[0],groups,info,actual,bank,C)
  original=wb(st[0]-C,w)
  if t>=14:
   work=[Packet.parse(e[1],t).forward(before,actual)[0] for e in opts]
   x0=Packet.parse(opts[4][0],t).forward(before,actual)
   assert all(np.array_equal(x,y) for x,y in zip(st,x0))
   assert np.array_equal(work[0],st[0])
  else:work=[st[0]]*5
  losses=np.stack([wb(x-C,w) for x in work]+[wb(loc-C,w)])
  assert np.isfinite(losses).all()
  if (losses[4]>original).any():validation['raw_positive']+=int((losses[4]>original).sum())
  measure.append(losses)
  stats.append([int(offers),int(steps)])
  qs.append(before[2])
 src=json.loads(historyfile.with_suffix('.json').read_text())['tests'][0]
 used=int(src['fixed'])+int(src['values'][11]['total_payload'])
 assert used<=24*9584
 writer(path,wire=wire,wire2=wire1,fit=fit,choice=code,loss=measure,labels=qs,
  groups=groupsummary,projection=stats,methods=RULES+['local_projection'],bytes=np.array([used]*5+[24*8432]))
 # The no-feedback local projection uses the identical open-loop original source,
 # with a 16-bit side value packed in each independent row.
 result=dict(task=TASK,seed=int(seed),panel=int(panel),trace=str(radio['tag'][panel]),ms=int(radio['deadline'][panel]),
   sec=time.perf_counter()-clock,sha=pdigest(path),feedback=pdigest(historyfile),metrics={k:float(v) for k,v in validation.items()})
 dump(stamp,result)
 print('CELL',TASK,seed,panel,round(result['sec'],2),result['metrics'].get('raw_positive',0),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='one':cell_case((int(sys.argv[2]),int(sys.argv[3])))
 else:
  targets=list(itertools.product(list(map(int,sys.argv[2:])),[1,4,7,10,13,16]+[p for p in range(18) if p%3!=1]))
  with mp.get_context('fork').Pool(int(sys.argv[1]),maxtasksperchild=6) as pool:
   for _ in pool.imap_unordered(cell_case,targets):pass
  print('CELL_COMPLETE',TASK,len(targets),flush=True)
