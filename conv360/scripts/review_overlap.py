"""Paired timing comparison for v14 after recovery, sharing only the same immutable targets.
No class labels, old decisions or current mask enter formation of a packet plan.
All recorded cycles, incl. slow cases, are kept. No throughput extrapolation.
"""
from review_kernel import *
from concurrent.futures import ThreadPoolExecutor
def build(frames,bank,hist):
 state=b.initial(24,bank)
 history=[]
 for j,wire in enumerate(frames):
  packet=Packet.parse(wire,j+1);history.append(packet)
  state=packet.forward(state,hist[:,j])
 return state[0]+RHO*state[1],history
from cellular import decodewire
import feedback as f
import review_kernel as kr
ST=Path('/dev/shm/ftc-verify-input')
def group_ack(a):
 # Only v1 through v12. Public side information parsed from the ACK frames.
 raw,frames,_,ws,digits,_=f.path_col(a.transpose(1,0,2))
 prev=[24]+[0]*131
 widths=[];messages=[];parts=[];q=1;z=0;cap=256**98
 for t,frame in enumerate(frames,1):
  tab,y,w,n2,prev=f.public_decode(prev,frame,t)
  widths.append(w);messages.append((tab,y,w,n2))
  assert w==ws[t-1]
  q,z,paid=f.advance(q,z,w,digits[t-1],cap);parts.append(paid)
  assert len(frame)-12+len(paid)<=128
 assert len(frames)==12 and max(map(len,parts))==0
 return z,f.byte_width(q),widths,messages,parts,cap
def release(old,seed,panel,bank,e,prior,masks,sz,pool):
 # Recreate the original v1–13 plaintexts. No actual bitmap for v13 or later is provided to the initializer.
 original=b.History(bank,b.CFG,prior)
 frames=[];history=[];older=group_ack(masks[:,:12]);known=[]
 for t in range(1,14):
  plan=original.release(bank.C[t],False);original.observe(None)
  base=b.encode(plan,t)
  assert b''.join(base)==bytes(old[t-1])
  frames.append(base)
 rep=[];n=24;gen=time.perf_counter_ns;st=None
 for t in [14]:
  # The ACK carries the bitmap of t-1 (v13 also completes old-history recovery).
  stamps=[gen()]
  last=f.observation(masks[:,t-2],t-1)
  raw=f.pack_vector(last,1024).to_bytes(30,'little')
  if t==14:
   rank,tail,widths,messages,parts,cap=older
   raw+=rank.to_bytes(tail,'little')
  stamps.append(gen())
  fresh=f.unpack_vector(int.from_bytes(raw[:30],'little'),1024,n)
  if t==14:
   x=f.recover(widths,parts,int.from_bytes(raw[30:],'little'),cap)
   group=[0]*24
   for r,w in zip(messages,widths):
    x,digit=divmod(x,w)
    group,v=f.decode_round(group,r,digit);known.append(v)
   assert x==0 and len(known)==12
  known.append(fresh)
  hist=ALL[np.asarray(known).T].astype('i4')
  stamps.append(gen())
  if pool is None:pre,history=build(frames,bank,hist)
  else:handle=pool.submit(build,frames,bank,hist)
  C=bank.C[t];w=bank.weight
  plan=original.release(C,False);original.observe(None);base=b.encode(plan,t)
  if pool is not None:pre,history=handle.result()
  stamps.append(gen())
  raw_packet=Packet.parse(base,t)
  replay=reverse(history,hist,raw_packet,C)
  stamps.append(gen())
  z=snapshot(plan,replay,raw_packet,C,w)
  stamps.append(gen())
  check(z,plan,pre,raw_packet,C,w)
  stamps.append(gen())
  _,_,wire,_,_,_=serial(plan,t,base,z,4)
  stamps.append(gen())
  assert z.metrics['unresolved_selected_groups']==0
  assert b''.join(base)==bytes(old[t-1]) and np.array_equal(hist,masks[:,:t-1])
  key=hashlib.sha256(b''.join(wire)).hexdigest()
  history.append(raw_packet)
  tm=np.diff(stamps)/1e6
  rec=dict(model=sz,task=TASK,seed=seed,link=panel,version=t,ack_version=t-1,ack_B=len(raw),wire_sha=key,
    screens=int(z.metrics['screenings']),peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    total_cpu=tm.sum(),**dict(zip(['ack_pack','ack_parse','critical','replay','fit','test','packing'],tm)))
  assert len(raw)<=128 and hist.shape==(24,t-1,10)
  rec.update(cores=2 if pool else 1)
  rep.append(rec)
 return rep

def run(sz,sd,probe,pool,cpus):
 lab='overlap_'+sz+'_'+TASK+f'_{sd}'+('_trial' if probe else '')
 dp=xlog.OUT/(lab+'.json')
 if dp.is_file():
  assert json.loads(dp.read_text())['sha']==pdigest(dp.with_suffix('.npz'));return
 source=ST/f'task30_{sz}_{TASK}_{sd}.npz';info=json.loads(source.with_suffix('.json').read_text())
 assert pdigest(source)==info['sha'] and info['radio']==pdigest(ROOT/'cell/radio.npz')
 radio=b.load(ROOT/'cell/radio.npz')
 bank=taskbank(sd);data=b.load(source)
 ans=[]
 seq=[1]if probe else np.random.default_rng(sd+116).permutation(info['profiles']).tolist()
 if sd==62001:seq=[1]+seq
 for k,p in enumerate(seq):
  gc.collect()
  args=(data[f'w{p}'],sd,p,bank,None,radio['prior'][p],radio['mask'][p,0].astype('i4'),sz)
  twin=[]
  for zone in ([None,pool] if (sd+k)%2 else [pool,None]):
   rec=release(*args,pool=zone)[0];rec['order']=len(twin)
   twin.append(rec)
  assert twin[0]['wire_sha']==twin[1]['wire_sha']
  if sd==62001 and not k:continue
  ans+=twin
  print('PAIR',sz,TASK,sd,p,[round(r['total_cpu'],1) for r in sorted(twin,key=lambda r:r['cores'])],flush=True)
 assert len(ans)==(2 if probe else 12)
 aux=dict(device=sz,source=pdigest(source),trial=int(probe),kernel=pdigest(Path(kr.__file__)),entry=pdigest(Path(__file__)),
    cpus=cpus,study=pdigest(xlog.S/'review_overlap_plan.json'))
 xlog.write(lab,dict(series=ans),aux)
def affinity(core):
 os.sched_setaffinity(0,{core})
 assert os.sched_getaffinity(0)=={core}
def cores():
 options=list(sorted(os.sched_getaffinity(0)))[:-1]
 def ids(u):return (Path(f'/sys/devices/system/cpu/cpu{u}/topology/core_id').read_text(),Path(f'/sys/devices/system/cpu/cpu{u}/topology/physical_package_id').read_text())
 primary=options[-1]
 secondary=next(x for x in options[-2::-1]if ids(x)!=ids(primary))
 return [primary,secondary]
if __name__=='__main__':
 cpus=cores();print('Affinity',cpus,flush=True)
 affinity(cpus[0])
 with ThreadPoolExecutor(max_workers=1,initializer=affinity,initargs=(cpus[1],))as pool:
  for sd in ([62001]if'probe'in sys.argv else NS):run(os.environ['CSIZE'],sd,'probe'in sys.argv,pool,cpus)
 print('OVERLAP_DONE',TASK,flush=True)
