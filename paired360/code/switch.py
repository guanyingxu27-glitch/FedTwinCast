if not __debug__:raise SystemExit('Run with assertions enabled')
import isolated as iso
import cpu_cost as e
from cpu_cost import *
infile=here/'clock_inputs'/'q15_massive.npz'
dest=here/'switch';dest.mkdir(exist_ok=True)
meta=json.loads(infile.with_suffix('.json').read_bytes())
assert pdigest(infile)==meta['sha']
blob=b.load(infile);w=blob['w']
points=[14,30,60,90,120,180,240,300,360]
e.selected=set(points)
packet=[Packet.parse(decodewire(frame),i+1) for i,frame in enumerate(blob['frames'])]
assert len(packet)==360
def stamp(z):return [wirehash(z[k])for k in ['single','ftc','local']]
def compare(sets,uses):
 assert all(np.array_equal(v,p)for v,p in zip(sets,uses))
def run(panel):
 out=dest/f'p{panel:02d}.npz';guard=out.with_suffix('.json')
 if guard.exists():
  info=json.loads(guard.read_bytes())
  assert info['sha']==pdigest(out) and info['src']==pdigest(Path(__file__))
  return
 assert not out.exists()
 timer=time.time_ns();rows=[];state=empty_state(24)
 data,_=cap.panel(panel,24)
 obs=data.transpose(1,0,2).astype('i4')
 codec=schedule(obs,128)
 cursor=0
 for t in points:
  e.t=t
  while cursor<t-2:
   state=packet[cursor].forward(state,obs[:,cursor])
   cursor+=1
  history=packet[:t-1]
  rx=obs[:,:t-1]
  entry=restore(blob['frames'][t-1],t)
  idx=list(blob['t']).index(t)
  C=blob['C'][idx]
  paid,_,width,_,_,_=codec[t]
  assert 30+width<=128
  gc.collect()
  if (panel+idx)%2==0:
   cold,p0,ro,a=input_ack(True,24,codec[t],rx,history,None)
   warm,p1,rw,b0=input_ack(False,24,codec[t],rx,history,state)
  else:
   warm,p1,rw,b0=input_ack(False,24,codec[t],rx,history,state)
   cold,p0,ro,a=input_ack(True,24,codec[t],rx,history,None)
  compare(cold,warm);compare([ro,p0],[rw,p1])
  precedent=None
  for j in [-1,0,1,2]:
   gc.collect()
   pieces=iso.separated(history,entry,C,w,t,ro,p0,permute(['ftc','single','local'],idx+panel+j))
   keys=stamp(pieces)
   if panel==0:assert keys[:2]==[k.tobytes().hex()for k in blob['wire'][idx,1:]]
   if j<0:precedent=keys;continue
   assert keys==precedent
   shared=pieces['replay_fit_ms']
   single=shared+pieces['single_pack_ms']+pieces['single_test_ms']
   ftc=shared+pieces['ftc_pack_ms']+pieces['ftc_test_ms']
   rows.append(dict(t=t,tau=t-2,history=t-1,panel=panel,rep=j,tail=width,prepaid=sum(map(len,paid)),load=width+30,
    group_count=pieces['groups'],checks=pieces['screens'],loss_pct=100-100*rx.mean(),
    form_ms=a[0],recover_ms=a[1],rebuild_ms=a[2],cold_ms=a.sum(),warm_ms=b0.sum(),replay_fit_ms=shared,ftc_ms=ftc,single_ms=single,local_ms=pieces['local_ms'],
    on_switch_ms=a.sum()+ftc,steady_ms=b0.sum()+ftc,on_switch_single_ms=a.sum()+single,steady_single_ms=b0.sum()+single,hash_ftc=keys[1],hash_single=keys[0],hash_lp=keys[2]))
 assert all(os.sched_getaffinity(int(j))=={cpu} for j in os.listdir('/proc/self/task'))
 np.savez_compressed(out,measurements=encode(rows))
 info=dict(src=pdigest(Path(__file__)),engine=pdigest(Path(e.__file__)),iso=pdigest(Path(iso.__file__)),panel=panel,sha=pdigest(out),masks=pdigest(cap.file),input=pdigest(infile),cpu=cpu,wall_s=(time.time_ns()-timer)/1e9,start=timer)
 guard.write_text(json.dumps(info,sort_keys=True))
 print('SWITCH',panel,round(info['wall_s'],2),len(rows),round(rows[-1]['on_switch_ms'],2),flush=True)
if __name__=='__main__':
 assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
 for panel in [0,4,7,11,1,5,8,12,2,6,9,13,3,10,14]:run(panel)
 print('SWITCH_ALL',flush=True)
