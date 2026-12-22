"""Fixed 128-byte processing study with a burst datagram between two processes on the same host.
Network round trip is deliberately outside the measured quantity.
"""
from review_sync import *
import socket,multiprocessing as mp
def sender(sock,port,todo):
 clock=time.perf_counter_ns
 sock.connect(('127.0.0.1',port))
 for frame in todo:
  token=sock.recv(1)
  assert token==b'\x01'
  ts=clock()
  datagram=ts.to_bytes(8,'little')+frame
  # 8 B timing field is local instrumentation; the actual ACK payload starts after it.
  assert sock.send(datagram)==len(datagram)
 sock.close()
def rounds(n):
 src=R/'data/panels.npz'
 with np.load(src) as z:
  m=z['mask'];ids=z['ids'];assert len(set(ids.flat))==360
 jobs=[];payloads=[];brief=[]
 for panel in range(15):
  mask=np.concatenate([m[(panel+j)%15] for j in range(max(n//24,1))])
  if n==12:
   rng=np.random.default_rng(1789);mask=mask[np.sort(np.stack([rng.permutation(x)for x in np.arange(24).reshape(3,8)]).T.ravel()[:12])]
  data=mask.transpose(1,0,2)
  raw,frames,reports,ws,digits,seconds=f.path_col(data)
  u=0;q=1;parts=[];plain=10*n//8;room=128-plain;lim=1<<(8*room);state=[n]+[0]*131;info=[];rad=[]
  for tau in range(1,24):
   j,y,w,n2,state=f.public_decode(state,frames[tau-1],tau)
   rad.append(w);info.append((j,y,w,n2));assert w==ws[tau-1]
   q,u,p=f.advance(q,u,w,digits[tau-1],lim);parts.append(p)
   assert len(p)+len(frames[tau-1])-12<=128
   payload=f.pack_vector(raw[tau],1024).to_bytes(plain,'little')+u.to_bytes(f.byte_width(q),'little')
   assert len(payload)<=128
   payloads.append(payload)
   jobs.append((panel,tau,raw,info[:],rad[:],digits[:tau],parts[:]))
 # No disk IO or use of clients' labels in timed path. The ACK is ready at the edge.
 # The wakeup octet controls the timing harness and is not charged as a switch command.
 osched=sorted(os.sched_getaffinity(0))
 sm=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);sm.bind(('127.0.0.1',0));sm.settimeout(35)
 tx=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);tx.bind(('127.0.0.1',0));tx.settimeout(35);dest=tx.getsockname()
 worker=mp.get_context('fork').Process(target=sender,args=(tx,sm.getsockname()[1],payloads));worker.start()
 assert len(osched)>=2
 os.sched_setaffinity(worker.pid,{osched[-3]});os.sched_setaffinity(0,{osched[-2]})
 tx.close()
 try:
  for panel,tau,raw,public,radices,truth,parts in jobs:
   sm.sendto(b'\x01',dest)
   packet,address=sm.recvfrom(256)
   arrival=clock()
   assert address==dest
   ts=int.from_bytes(packet[:8],'little')
   payload=packet[8:]
   fresh=f.unpack_vector(int.from_bytes(payload[:plain],'little'),1024,n)
   tail=int.from_bytes(payload[plain:],'little')
   z=f.recover(radices,parts,tail,lim)
   ds=[]
   for w in radices:z,d=divmod(z,w);ds.append(d)
   moved=clock();state=[0]*n;response=[]
   for rep,d in zip(public,ds):
    state,p=f.decode_round(state,rep,d);response.append(p)
   end=clock()
   assert z==0 and ds==truth and response==raw[:tau] and fresh==raw[tau]
   brief.append(dict(n=n,panel=panel,tau=tau,payload=len(payload),overhead=40,wire=len(payload)+40,
          loopback_ms=(arrival-ts)/1e6,extract_ms=(moved-arrival)/1e6,decode_ms=(end-moved)/1e6,
          local_ms=(end-ts)/1e6,raw_history_B=(tau+1)*plain,bytes_pre=sum(map(len,parts))))
 finally:
  sm.close();worker.join(40)
 assert worker.exitcode==0 and len(brief)==345
 write(f'loop{n}',{'local':brief},dict(n=n,source=dig(src),service=dig(S/'review_sync.py'),loop=dig(Path(__file__)),
               peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
if __name__=='__main__':
 n=int(sys.argv[1]);assert n in (12,24,48,96)
 if not (OUT/f'loop{n}.json').exists():rounds(n)
