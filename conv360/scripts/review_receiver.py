"""Single-terminal CPU cost, two decoder implementations on identical received packets.
Uses the same sent wire bytes / receiver histories / reference matrices as the task audit.
"""
import os,sys
if __name__=='__main__':
 cpu=sorted(os.sched_getaffinity(0))[-1]
 assert all(os.getenv(e)=='1' for e in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'])
 os.sched_setaffinity(0,{cpu})
from cellular import *
def affinity():
 tabs=[os.sched_getaffinity(int(j))for j in os.listdir('/proc/self/task')]
 assert all(s=={cpu} for s in tabs)
 return len(tabs)
def raw_alt(blob,t):
 pair=[dual.unpack(f,t,j)for j,f in enumerate(decodewire(blob),1)]
 return tuple(Packet.parse([el[i]for el in pair],t)for i in (1,2))
import review_sync as audit
import subprocess
def idle():
 r=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
 assert not r.stdout.strip(),r.stdout
 return [time.time(),list(os.getloadavg())]


import gc,time,sys
recipe=audit.S/'review_receiver_plan.json'
spec=json.loads(recipe.read_text())
clock=time.perf_counter_ns
inbox=Path('/dev/shm/ftc-verify-input')
t=spec['release']
def split(m,parts):
 if m=='fedtwincast':
  pairs=[dual.unpack(f,t,j) if f else ((),None,None) for j,f in enumerate(parts,1)]
  return [p[1] for p in pairs],[p[2] for p in pairs],None
 if m=='local_projection':return lp.receive(parts,t)
 return parts,None,None
def status(old,got):return got if got else (11 if old else 0)
def ref(m,parts,st,mask,weight):
 x,v,k=st
 orig,alt,codes=split(m,parts)
 y,d,last,n=b.sparse_payload(orig,t,b.CFG,x,v,k)
 if m=='fedtwincast':
  work=b.sparse_payload(alt,t,b.CFG,x,v,k)[0]
 elif m=='local_projection':
  work=lp.sweep(y[None],lp.grouped(orig,t),codes,mask[None],weight)[0][0]
 else:work=y
 return y,d,status(k,last),work
def fused(m,parts,st,mask,weight):
 # Reuse common atoms, predictions and original updates inside one receiver.
 X,V,r=st
 orig,alt,codes=split(m,parts)
 vel=V*b.CFG.rho();u=X+vel;y=u.copy();work=None
 dup=set();last=0;local=[]
 ft=m=='fedtwincast';proj=m=='local_projection'
 for j,f in enumerate(orig,1):
  if f is None:continue
  _,control=dual.parse(f,t,j,b.VER)
  if control>>16:raise ValueError('unexpected control')
  last=j
  for h,(row,q,a) in enumerate(lp.atoms(f)):
   if row in dup:raise ValueError('duplicate row')
   dup.add(row)
   o=28+192*h;g=row//32
   l=f[o+1+r];d=f[o+12+r]if r else 0
   pos=q@u[g]
   inc=np.outer(q,(l/b.LAM)*a-(d/b.DEL)*pos)
   if ft:
    f1=alt[j-1];lp1=f1[o+1+r];d1=f1[o+12+r]if r else 0
    if lp1!=l or d1!=d:
     if work is None:work=y.copy()
     work[g]+=np.outer(q,(lp1/b.LAM)*a-(d1/b.DEL)*pos)
    elif work is not None:work[g]+=inc
   if proj and codes[row]!=lp.MISS:local.append((g,q,a,codes[row]))
   y[g]+=inc;vel[g]+=float(b.CFG.velocity)*inc
 if local:
  lo,hi=lp.bounds([z[3] for z in local])
  for j,(g,q,a,_)in enumerate(local):
   den=(a@a)*(q@q)
   if den<=0:continue
   now=(q@(y if work is None else work)[g])@a/den
   step=min(hi[j],max(lo[j],now))-now
   if step:
    if work is None:work=y.copy()
    work[g]+=np.outer(q,a*step)
 return y,vel,status(r,last),y if work is None else work
def case(bank,raw,p):
 bits=np.load(ROOT/'cell/radio.npz')['mask'][p,0]
 st=b.initial(24,bank)
 for j in range(1,t):
  part=decodewire(raw[f'w{p}'][j-1])
  st=Packet.parse(part,j).forward(st,bits[:,j-1])
 actual=bits[:,t-1].astype('i4')
 orig=decodewire(raw[f'w{p}'][t-1]);base=Packet.parse(orig,t).forward(st,actual)
 blob=raw[f'u{p}'][4];dualwire=decodewire(blob)
 d0,d1=raw_alt(blob,t);candidate=d1.forward(st,actual)[0]
 assert all(np.array_equal(a,b_)for a,b_ in zip(base,d0.forward(st,actual)))
 groups,codes=local_bytes(orig,bank.C[t],t)
 proj=paired_work(base[0],groups,codes,actual,bank,bank.C[t])[0]
 lpwire=[lp.embed(f,t,j,codes)for j,f in enumerate(orig,1)]
 wire=dict(zip(spec['methods'],[orig,lpwire,dualwire]))
 for frames in wire.values():assert 280+sum(map(len,frames))==8432
 targets=dict(zip(spec['methods'],[base[0],proj,candidate]))
 for m,l in zip(spec['methods'],[0,5,4]):
  np.testing.assert_allclose(wb(targets[m]-bank.C[t],bank.weight),raw[f'l{p}'][l],rtol=1e-12,atol=1e-8)
 for i,flag in enumerate(actual):
  parts={m:[f if v else None for f,v in zip(frames,flag)]for m,frames in wire.items()}
  received={sum(len(f)+28 for f in fs if f)for fs in parts.values()}
  assert len(received)==1
  yield i,flag,(st[0][i],st[1][i],int(st[2][i])),parts,received.pop(),tuple(u[i]for u in base),{m:u[i]for m,u in targets.items()}
def run(size,sd,probe=False):
 tag=f'receiver_{size}_{TASK}_{sd}'+('_pilot' if probe else '')
 dest=audit.OUT/(tag+'.json')
 if dest.exists():
  d=json.loads(dest.read_text());assert d['sha']==pdigest(dest.with_suffix('.npz')) and d['entry']==pdigest(Path(__file__));return
 source=inbox/f'task30_{size}_{TASK}_{sd}.npz';info=json.loads(source.with_suffix('.json').read_text())
 assert info['sha']==pdigest(source) and info['radio']==pdigest(ROOT/'cell/radio.npz')
 assert info['profiles']==spec['profiles'] and info['model']==size and info['seed']==sd and info['task']==TASK
 for key,name in [('bank',f'intent_a_{sd}.npz'),('filt',f'sens_intent_{sd}.npz')]:assert info[key]==pdigest(O/name)
 raw=b.load(source)
 bank=taskbank(sd);records=[]
 prior=[]if probe else idle()
 rng=np.random.default_rng(sd+spec['order_seed'])
 choices=[(k,m) for k in spec['implementations']for m in spec['methods']]
 for p in spec['profiles'][:1 if probe else None]:
  for i,mask,old,parts,arrived,base,work in case(bank,raw,p):
   for j in range(-spec['warmup'],spec['repeat']):
    for rank,c in enumerate(rng.permutation(len(choices))):
     layout,m=choices[c];packet=parts[m]
     dec=ref if layout=='reference'else fused
     before=clock()
     body=dec(m,packet,old,mask,bank.weight)
     duration=clock()-before
     assert body[2]==base[2]
     delta=max(float(np.max(np.abs(body[k]-base[k])))for k in [0,1])
     diff=float(np.max(np.abs(body[3]-work[m])))
     assert np.isfinite(body[3]).all() and max(delta,diff)<1e-10,(i,p,layout,m,delta,diff)
     if j>=0:records.append(dict(model=size,task=TASK,seed=sd,profile=p,terminal=i,bits=''.join(map(str,mask)),counts=int(mask.sum()),
         arrived=arrived,layout=layout,method=m,order=rank,rep=j,time_ns=duration,cache_diff=delta,work_diff=diff,
         changed=int(not np.array_equal(work[m],base[0]))))
  print('PROFILE',tag,p,len(records),flush=True)
 assert len(records)==(1 if probe else 6)*24*6*3
 libs={m.__name__:pdigest(Path(m.__file__))for m in (b,lp,dual,sys.modules['cellular'],sys.modules['broadcast'])}
 audit.write(tag,dict(receiver=records),dict(entry=pdigest(Path(__file__)),protocol=pdigest(recipe),source=info['sha'],
    cpus=list(os.sched_getaffinity(0)),libs=libs,thread_count=affinity(),prior=prior,after=[]if probe else idle(),probe=probe))
if __name__=='__main__':
 affinity()
 gc.disable()
 probe='probe'in sys.argv
 for sd in spec['seeds'][:1 if probe else None]:
  run(os.environ['CSIZE'],sd,probe)
  gc.collect()
 print('END_CLIENT',TASK,flush=True)
