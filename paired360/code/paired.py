from original import *
from closed import Packet,transform,wb,RHO
from broadcast import ALL,RULES,reverse,qd,dual
from rules import update_gains
import local_projection as lp
import argparse,platform,resource
path=Path(__file__).resolve().parent
plan=path/'protocol.json'
p=json.loads(plan.read_bytes())
dest=path.parent/'results'/SZ/TASK
dest.mkdir(exist_ok=True,parents=True)
masks=C/'analysis/masks360.npz'
assert sha(masks)==p['masks'] and list(RULES)==['baseline','mean','full','singleton','fedtwincast']
if not __debug__:raise SystemExit('Run with assertions enabled')
binding=json.loads((path.parent/'binding.json').read_bytes())
assert sha(S/'transfer.py')==binding['runtime']['conv360/scripts/transfer.py']
assert sha(S/'original.py')==binding['runtime']['conv360/scripts/original.py']
selection=binding['locks'][SZ+'_'+TASK]
mask=loadz(masks)
taps=list(filter(bins,range(1,361)))
act=path.parent/'sealed'/(SZ+'_actions.npz')
action_id=sha(act)
assert action_id==binding['actions'][SZ]
def digest(parts):return hashlib.sha256(b''.join(parts)).hexdigest()
def sig(arr):return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
def anchor(seed,link):
 key=f'{TASK}_{seed}_{link:02d}_'
 with np.load(act)as g:
  return tuple(g[key+k]for k in ['hash','target','wire','codes','idx'])
def hexrow(x):return x.tobytes().hex()
def direct(old,C,state):

 labels=state[2]
 u=state[0]+RHO*state[1]
 x=np.empty((24,41,256));y=np.empty((41,256))
 for g,j in old.here:
  x[:,j]=old.Q[j]@u[:,g];y[j]=old.Q[j]@C[g]
 return qd.Projected(y-x,x,np.zeros((24,41,41)),labels,np.ones(24),y,[])
def replica(old,plan,base,t,proj,codes):
 labels=np.unique(proj.label);pair=qd.propose(plan,proj)
 wires=[];packets=[]
 for code in codes:
  if packets and np.array_equal(code,codes[0]):
   packets.append(packets[0]);wires.append(wires[0]);continue
  assert not code[np.setdiff1d(np.arange(12),labels)].any()
  alt=b.encode(update_gains(plan,labels,pair,code[labels]),t)
  wire=dual.dual(base,alt,labels.tolist(),code[labels]!=0,t)
  assert sum(map(len,wire))+280==8432
  decoded=[dual.unpack(f,t,j)for j,f in enumerate(wire,1)]
  assert all(a[0]==tuple(labels) for a in decoded)
  packet=Packet.parse([a[2]for a in decoded],t)
  assert np.array_equal(packet.Q,old.Q)and np.array_equal(packet.A,old.A)
  assert np.array_equal(packet.l[labels],Packet.parse(alt,t).l[labels])
  packets.append(packet);wires.append(wire)
 return packets,wires
def offer(frames,target,t):
 groups=lp.grouped(frames,t);codes,_=lp.make_codes(groups,target)
 data=[lp.embed(f,t,j,codes) for j,f in enumerate(frames,1)]
 assert sum(map(len,data))+280==8432
 received,_,read=lp.receive(data,t)
 assert read==codes and received==frames
 return groups,read,data
class Driver:
 def __init__(self,sd):
  self.sd=sd
  self.d=Last(float(os.getenv('FRACTION','.106')))
  self.held=Metrics(self.d,3)
  self.train=prep_long(self.d,sd,360)
  self.roster=hashfields(*self.train[-1])
  self.y=self.held.y.astype('u1');self.who=self.held.who.astype('u1')
  self.locker=selection['sha256']
 def replay(self,i,probe):
  start=time.perf_counter()
  d=self.d;sd=self.sd;held=self.held
  H,T,W,on,idx=anchor(sd,i);idx=int(idx)
  assert idx==selection['index']
  hashes=list(map(hexrow,H))
  outfile=dest/f's{sd}_p{i:02d}.npz'
  seal=outfile.with_suffix('.json')
  if outfile.exists()!=seal.exists():
   raise ValueError('Incomplete result pair. Preserve the partial files before retrying.')
  if seal.is_file():
   info=json.loads(seal.read_bytes())
   assert (info['size'],info['task'],info['seed'],info['panel'])==(SZ,TASK,sd,i)
   assert info['mode']=='archive_checked' and info['bytes']==outfile.stat().st_size
   assert info['local']==sha(Path(lp.__file__)) and info['framework']==sha(S/'original.py')
   assert info['source_code']==binding['transfer'] and info['runtime_transfer']==sha(S/'transfer.py')
   assert sha(outfile)==info['sha']and info['source']==hashes[0]and info['plan']==sha(plan)and sha(Path(__file__))==info['code'] and info['sealed']==action_id and info['selection_mode']==binding['mode']
   print('ALREADY',i,flush=True);return
  bank,A,B,head,(own,players,batches)=self.train;w=bank.weight
  rates=np.array([REF_RATES['fedtwincast']*MUL[idx]*sched(t,'decay')for t in range(1,361)])
  ack=mask['feedback'][i]
  assert hashes[1:9]==[binding['transfer'],self.locker,self.roster,sig(rates),sig(players),sig(ack),sig(self.y),sig(np.asarray(list(filter(bins,range(361)))))]
  assert np.all(ack+8432<=9584)
  m=mask['observed'][i].astype('i4')
  seen=ALL[mask['history'][i].T].astype('i4')
  assert np.array_equal(seen,m[:,:13])
  server=Server(B,rates[0]);base=b.History(bank,b.CFG,mask['prior'])
  cache=b.initial(24,bank)
  hist=[];targets=[];frames=[];oldwires=[];tim=[];loss=[];ce=[];pred=[];choices=[];samples=[];floor=[]
  retries=[];different=[];same=[];hLocal=hashlib.sha256()
  end=probe or 360
  for t,(users,items)in enumerate(zip(players,batches),1):
   a0=time.perf_counter()
   server.opt.param_groups[0]['lr']=float(rates[t-1])
   init=gpu32(bank.decode(cache[0][users]))
   g=train_local(d,A,head,init,items,tuple(d.context(x.ravel())for x in items))
   B1=server.push(g)
   assert hasher(take(B1))==hexrow(T[t-1]),('target',sd,i,t,hasher(take(B1))[:12],hexrow(T[t-1])[:12])
   C0=transform(bank,B1)
   a1=time.perf_counter()
   row=base.release(C0,False);base.observe(None)
   wire=b.encode(row,t)
   assert digest(wire)==hexrow(W[t-1,0]),('original',sd,i,t)
   old=Packet.parse(wire,t)
   a2=time.perf_counter()
   if t>=14:
    pk,seq=replica(old,row,wire,t,direct(old,C0,cache),on[t-1])
    if list(map(digest,seq))!=list(map(hexrow,W[t-1,1:])):
     past=np.concatenate((seen,m[:,13:t-1]),axis=1)
     pk,seq=replica(old,row,wire,t,reverse(hist,past,old,C0)[0],on[t-1])
     retries.append(t)
    assert list(map(digest,seq))==list(map(hexrow,W[t-1,1:])),('wire',sd,i,t)
   else:
    pk=[old,old];seq=[wire,wire]
    assert np.all(W[t-1]==W[t-1,0])
   a3=time.perf_counter()
   groups,codes,lpwire=offer(wire,C0,t);hLocal.update(b''.join(lpwire))
   a4=time.perf_counter()

   rx=m[:,t-1]
   after=old.forward(cache,rx)
   w0=after[0]
   w1=pk[0].forward(cache,rx)[0] if t>=14 else w0
   w2=w1 if pk[1]is pk[0]else pk[1].forward(cache,rx)[0]
   w3,bound,_,_=lp.sweep(w0,groups,codes,rx,w)
   hist.append(old);cache=after
   if t in (1,13,14,30,60,120,180,240,300,360):
    for j in (0,11,23):
     f,_,cc=lp.receive([v if u else None for v,u in zip(lpwire,rx[j])],t)
     check=lp.sweep(w0[j:j+1],lp.grouped(f,t),cc,rx[j:j+1],w)[0]
     assert np.max(np.abs(check-w3[j]))<1e-10
   states=[w0,w1,w2,w3]
   v=np.stack([wb(u-C0,w)for u in states])
   if not (np.max(v[2]-v[0])<=0 and np.max(v[3]-v[0]+bound)<1e-8 and np.isfinite(v).all()):
    failure=path.parent/'failures'/f'{SZ}_{TASK}_{sd}_{i}_{t}_{time.time_ns()}.json'
    stamp(failure,dict(seed=sd,panel=i,round=t,task=TASK,model=SZ,nonfinite=int((~np.isfinite(v)).sum()),violations=int((v[2]>v[0]).sum()),local_bound_violations=int((v[3]-v[0]+bound>=1e-8).sum())))
    raise AssertionError('Protection or finite-value check failed')
   loss.append(v);floor.append(bound)
   same.append([np.all(w1==w2,axis=(1,2,3)),np.all(w3==w2,axis=(1,2,3))])
   a5=time.perf_counter()
   scores=[];logloss=[];scored={}
   for k,u in enumerate(states):
    if id(u)not in scored:
     _,res,bce=held.results(A,gpu32(bank.decode(u)),head)
     assert np.isfinite(bce).all()
     scored[id(u)]=(res.astype('u1'),np.bincount(self.who,weights=bce,minlength=24))
    pred1,log1=scored[id(u)];scores.append(pred1);logloss.append(log1)
   pred.append(scores);ce.append(logloss)
   tim.append(np.diff([a0,a1,a2,a3,a4,a5,time.perf_counter()]))
   if sd==62001 and i==0 or sd==62001 and t in (14,60,120,240,360):
    frames.append(b''.join(wire));targets.append(C0);samples.append(t)
   if t in (1,14,30)or t%60==0:
    print('REPLAY',SZ,TASK,sd,i,t,'s',round(time.perf_counter()-start,2),'peak',torch.cuda.max_memory_allocated()//10**6,'fallback',len(retries),'ms',np.round(np.array(tim).mean(0)*1000,2),flush=True)
   if t==end:break
  if probe:return
  yhat=np.array(pred);z=np.array(loss)
  assert sig(z[:,:3])==hashes[9],('loss',sd,i)
  assert sig(yhat[np.asarray(taps)-1][:,[0,2]])==hashes[10],('validation taps',sd,i)
  assert sig(yhat[-1,:3])==hashes[11],('last',sd,i)

  if i==0 and sd==62001:
   timed=outfile.with_suffix('.bench.npz')
   with timed.open('wb')as f:np.savez_compressed(f,base=np.array([np.frombuffer(v,'u1')for v in frames]),C=targets,w=w,seed=sd,link=i,version=samples)
  tmp=outfile.with_suffix('.tmp')
  with tmp.open('wb')as f:np.savez_compressed(f,pred=yhat,y=self.y,who=self.who,ce=ce,loss=z,eq=same,lower=floor,sec=tim)
  tmp.replace(outfile)
  stamp(seal,dict(seed=sd,task=TASK,size=SZ,panel=i,source=hashes[0],wirelp=hLocal.hexdigest(),sha=sha(outfile),plan=sha(plan),sealed=action_id,
      code=sha(Path(__file__)),local=sha(Path(lp.__file__)),framework=sha(S/'original.py'),selection_mode=binding['mode'],runtime_transfer=sha(S/'transfer.py'),source_code=hashes[1],retries=retries,
      seconds=time.perf_counter()-start,peak=torch.cuda.max_memory_allocated(),bytes=outfile.stat().st_size,mode='archive_checked'))
  print('SAVED',SZ,TASK,sd,i,round(time.perf_counter()-start,1),flush=True)
if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('seed',type=int,choices=SEEDS);parser.add_argument('links',type=int,nargs='+',choices=range(15))
 parser.add_argument('--probe',type=int,default=0,choices=range(361))
 a=parser.parse_args()
 tester=Driver(a.seed)
 for i in a.links:tester.replay(i,a.probe)
