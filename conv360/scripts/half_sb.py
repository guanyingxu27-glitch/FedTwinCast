"""Transport-precision sensitivity experiment, reliable reception and fixed subspaces."""
from viewtrain import *
import argparse,fcntl
loc=DIR/'half_sb'/SZ/TASK
grid0=PARS['rates']['fedsb']
seal_file=loc/'selection.json'
def signature():return {**book(),'half_sb.py':sha(Path(__file__))}
def target(stage,sd,k):return loc/stage/f'{sd}_{k}.npz'
def exists(p):
 j=p.with_suffix('.json')
 if not j.is_file():return False
 v=json.loads(j.read_text())
 assert v['sha']==sha(p) and v['sources']==signature()
 return True
def choose():
 files={};budget=set();records=[];horiz=set()
 for i,lr in enumerate(grid0):
  cohort=[]
  for seed in SEEDS:
   p=target('val',seed,i);assert exists(p),p
   u=loadz(p)
   assert not {'test','tpred','tce','ty'}.intersection(u)
   assert len(u['ticks'])==10 and u['valid'].shape==(10,3) and lr==u['rate']
   assert np.array_equal(u['valid'][:,0],(u['vpred']==u['vy']).mean(1))
   budget.add(int(u['cap']));horiz.add(int(u['ticks'][-1]))
   files[p.name]=sha(p)
   cohort.append(u['valid'][:,0].reshape(2,5))
  records.append(np.mean(cohort,axis=(0,2)).tolist())
 assert len(budget)==len(horiz)==1
 pick=np.argmax(records,axis=0).tolist()
 m=dict(tasks=TASK,size=SZ,choices=pick,scores=records,files=files,model=signature(),horizon=horiz.pop(),cap=budget.pop())
 if seal_file.exists():assert json.loads(seal_file.read_text())==m
 else:stamp(seal_file,m)
 print('FP16_LOCK',SZ,TASK,m['horizon'],pick,sha(seal_file),flush=True)
def send(a):
 # Exercise the byte serialization and FP32 decoder, including upload.
 v=a.to(torch.float16).contiguous()
 raw=take(v).astype('<f2',copy=False).tobytes()
 assert len(raw)==a.numel()*2
 u=gpu32(np.frombuffer(raw,dtype='<f2').reshape(tuple(a.shape)).astype('f4'))
 assert torch.equal(v.float(),u) and torch.isfinite(u).all()
 return u,hashlib.sha256(raw).hexdigest()
def operate(d,seed,phase):
 held=phase=='held'
 if held:
  ask=json.loads(seal_file.read_text());assert ask['model']==signature()
  ids=sorted(set(ask['choices']))
 else:ids=range(7)
 job=Paired(phase,seed,d);view=job.view
 _,A,B,head,(owner,prior,samp)=job.config
 init=[sizebase(head),view.cost,SZ_AB]
 first=comm(init,[2048]*8,[2048])
 nxt=comm([],[2048]*8,[2048])
 assert first[5]==8*2160 and first[6]==2160 and nxt[8]==19440
 fc=comm([init[0],init[1],8*528],[2560]*8,[8432],1054,True)
 cap=fc[4]+360*(8432+8*2672)+12*1031+348*1054
 n=(cap-first[4])//nxt[8]
 assert 400<n<630
 if held:assert ask['cap']==cap and ask['horizon']==n
 full=prep_long(d,seed,3*((n+2)//3))[-1]
 active,batches=full[1][:n],full[2][:n]
 assert np.array_equal(owner,full[0]) and np.array_equal(prior,active[:360]) and np.array_equal(samp,batches[:360])
 basis1,basis2,ret=view.subspace(A,B,head)
 bsha=hashfields(take(basis1),take(basis2))
 a=basis1.repeat(8,1,1);b0=basis2.repeat(8,1,1)
 common=pth('val',seed,'fedsb',0)
 assert done(common)
 control=loadz(common)
 assert control['basis_sha']==bsha and job.roster==control['roster'] and view.fitref==control['readout']
 ticks=[h-z for h in [360,n] for z in [24,18,12,6,0]]
 for k in ids:
  rate=grid0[k];p=target(phase,seed,k)
  if exists(p):continue
  started=time.perf_counter()
  values=[];pred=[];result=[];yh=[];ce=[];wire=[];server=[];rates=[];extra=[]
  middle=torch.zeros(32,32,device='cuda')
  for t,(ix,items) in enumerate(zip(active,batches),1):
   lr=rate*sched(t,'decay');rates.append(lr)
   upd=view.adam(d,head,items,a,b0,lr,base=(A,B),R=middle)
   up,p0=send(upd)
   mean=up.mean(0)
   middle,p1=send(mean);wire.append((p0,p1));server.append(hasher(take(middle)))
   if t in ticks:
    args0=(view,basis1,middle@basis2,head,(A,B))
    score,o,_=job.valid.evaluate(*args0);values.append(score);pred.append(o)
   if held and t in (360,n) and k==ask['choices'][int(t>360)]:
    sc,o2,c=job.hset.evaluate(*args0);result.append(sc);yh.append(o2);ce.append(c);extra.append(t)
  cost=np.cumsum([first]+[nxt]*(n-1),0)
  out=dict(size=SZ,task=TASK,seed=seed,k=k,rate=rate,rates=rates,roster=job.roster,
    extended=hashfields(owner,active,batches),basis=bsha,readout=view.fitref,wire=wire,
    server=server,cost=cost,cap=cap,ticks=ticks,valid=values,vy=job.valid.y.astype('u1'),vpred=np.array(pred,'u1'))
  assert np.isfinite(values).all() and np.array_equal((out['vpred']==out['vy']).mean(1),np.asarray(values)[:,0])
  if held:
   ref=target('val',seed,k);assert exists(ref) and ask['files'][ref.name]==sha(ref)
   for field,v in loadz(ref).items():assert np.array_equal(v,np.asarray(out[field])),field
   out.update(test_ticks=extra,test=result,ty=job.hset.y.astype('u1'),tpred=np.array(yh,'u1'),tce=ce,lock=sha(seal_file))
  p.parent.mkdir(exist_ok=True,parents=True);f=p.with_suffix('.stage')
  with f.open('wb') as fp:np.savez_compressed(fp,**out)
  f.replace(p)
  stamp(p.with_suffix('.json'),dict(sha=sha(p),sources=signature(),phase=phase,seed=seed,k=k,seconds=time.perf_counter()-started,peak=torch.cuda.max_memory_reserved()))
  print('HALF_SB',SZ,TASK,phase,seed,k,n,'end',cost[-1,8],round(time.perf_counter()-started,2),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('phase',choices=['val','seal','held'])
 p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
 args=p.parse_args()
 if args.phase=='seal':choose()
 else:
  d=Last(.14)
  for seed in args.seeds:
   dest=loc/(args.phase+str(seed)+'.lock')
   dest.parent.mkdir(exist_ok=True,parents=True)
   with dest.open('a')as lock:
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:continue
    operate(d,seed,args.phase)
 print('END_HALF_SB',SZ,TASK,args.phase,flush=True)
