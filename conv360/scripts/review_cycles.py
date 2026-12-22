"""Paired sequential measurement on actual recorded v13–v24 CellReplay radio input.
No class labels, old decisions or current mask enter formation of a packet plan.
All recorded cycles, incl. slow cases, are kept. No throughput extrapolation.
"""
from review_kernel import *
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
def release(old,seed,panel,bank,e,prior,masks,sz):
 # Recreate the original v1–13 plaintexts. No actual bitmap for v13 or later is provided to the initializer.
 original=b.History(bank,b.CFG,prior)
 frames=[];history=[];older=group_ack(masks[:,:12]);known=[]
 for t in range(1,14):
  plan=original.release(bank.C[t],False);original.observe(None)
  base=b.encode(plan,t)
  assert b''.join(base)==bytes(old[t-1])
  frames.append(base)
 rep=[];n=24;gen=time.perf_counter_ns;st=None
 for t in range(14,25):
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
  # One-time full reconstruction after switch, then one new observation per release.
  if t==14:
   st=b.initial(n,bank)
   for j,wire in enumerate(frames):
    packet=Packet.parse(wire,j+1);history.append(packet)
    st=packet.forward(st,hist[:,j])
  else:
   st=history[-1].forward(st,hist[:,-1])
  pre=st[0]+RHO*st[1]
  stamps.append(gen())
  C=bank.C[t];w=bank.weight
  plan=original.release(C,False);original.observe(None);base=b.encode(plan,t)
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
  if t==24:assert b''.join(wire)==bytes(e)
  key=hashlib.sha256(b''.join(wire)).hexdigest()
  history.append(raw_packet)
  tm=np.diff(stamps)/1e6
  rec=dict(model=sz,task=TASK,seed=seed,link=panel,version=t,ack_version=t-1,ack_B=len(raw),wire_sha=key,
    screens=int(z.metrics['screenings']),peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    total_cpu=tm.sum(),**dict(zip(['ack_pack','ack_parse','state','source','replay','fit','test','packing'],tm)))
  assert len(raw)<=128 and hist.shape==(24,t-1,10)
  rep.append(rec)
 return rep
def run(sz,sd,probe):
 lab='cycles_'+sz+'_'+TASK+f'_{sd}'+('_trial' if probe else '')
 dp=xlog.OUT/(lab+'.json')
 if dp.is_file():
  assert json.loads(dp.read_text())['sha']==pdigest(dp.with_suffix('.npz'));return
 source=ST/f'task30_{sz}_{TASK}_{sd}.npz';info=json.loads(source.with_suffix('.json').read_text())
 assert pdigest(source)==info['sha'] and info['radio']==pdigest(ROOT/'cell/radio.npz')
 radio=b.load(ROOT/'cell/radio.npz')
 bank=taskbank(sd);data=b.load(source)
 ans=[]
 profiles=[1]if probe else np.random.default_rng(sd+2212).permutation(info['profiles']).tolist()
 for p in profiles:
  gc.collect()
  arr=release(data[f'w{p}'],sd,p,bank,data[f'u{p}'][4],radio['prior'][p],radio['mask'][p,0].astype('i4'),sz)
  ans+=arr
  print('FRAME',sz,TASK,sd,p,round(np.max([u['total_cpu']for u in arr]),3),flush=True)
 assert len(ans)==11*len(profiles)
 aux=dict(device=sz,source=pdigest(source),trial=int(probe),kernel=pdigest(Path(kr.__file__)),entry=pdigest(Path(__file__)),
           cpus=sorted(os.sched_getaffinity(0)),study=pdigest(xlog.S/'review_cycles_plan.json'))
 xlog.write(lab,dict(series=ans),aux)
if __name__=='__main__':
 os.sched_setaffinity(0,{sorted(os.sched_getaffinity(0))[-1]})
 for sd in ([62001]if'probe'in sys.argv else NS):run(os.environ['CSIZE'],sd,'probe'in sys.argv)
 print('CYCLES_DONE',TASK,flush=True)
