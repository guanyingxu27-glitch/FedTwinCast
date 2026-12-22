"""CPU measurements after feedback recovery. All 41 transmitted records are real.
For H different from ten, only the arithmetic kernel receives a synthetic grouping of the
same records. These tests do not encode alternative packet formats or change the model.
"""
from panels import *
import resource,collections,csv,sys,time,platform,gc,os,hashlib
from types import SimpleNamespace
import review_sync as xlog
clock=time.perf_counter_ns
def snapshot(plan,replay,pkt,C,w):
 p,inv,ix=replay
 z=Decision.__new__(Decision)
 labels,k,mat=qd.labels_of(p);pair=qd.propose(plan,p)
 z.labels=labels;z.k=k;z.inv=inv;z.ix=ix;z.p=p;z.pair=pair
 z.codes=[];z.scores=[];z.hist=[];z.records=False;z.seen={};z.metrics=collections.Counter();z.stat=collections.Counter()
 z.orig,z.edit=code_values(pkt,labels,pair)
 return z
def check(z,plan,pre,pkt,C,w,prunecheck=False):
 z.g=qd.contributions(plan,z.p,w,z.pair);z.setup=(pkt,C,w,pre,None)
 z.ref,fp,z.support,z.certs=dense_coeff(pkt,pre,C,w,z.ix,z.p.label,*z.pair,z.k,z.p)
 for j,r in enumerate(z.labels):z.group(j,r,prunecheck)
 z.codes=np.array(z.codes).T;z.scores=np.array(z.scores).T
 return z
def readone(frames,t,mask,state):
 x,v,r=state
 f=[dual.unpack(z,t,j) if m else (0,None,None) for j,(m,z) in enumerate(zip(mask,frames),1)]
 xx,vv,k,_=b.sparse_payload([u[1] for u in f],t,b.CFG,x,v,r)
 ww,_,_,_=b.sparse_payload([u[2] for u in f],t,b.CFG,x,v,r)
 return xx,vv,k,ww

def trials(z,plan,w,k):
 # Freeze the pooled proposal for each history; all packet gains changed.
 # The record assignment is in transmitted order. k=10 retains the canonical frame.
 u=np.arange(41)*k//41+1
 if k!=10:plan=SimpleNamespace(**{**vars(plan),'start':u})
 assert np.array_equal(np.unique(plan.start),np.arange(k)+1)
 g=qd.contributions(plan,z.p,w,z.pair,H=k)
 if k==10:
  for i,j in zip((g.a,g.b,g.c),(z.g.a,z.g.b,z.g.c)):np.testing.assert_array_equal(i,j)
 gg=g.rows(z.inv)
 return np.ascontiguousarray(gg.a),np.ascontiguousarray(gg.b+gg.c),np.bincount(plan.start)[1:].tolist()
def bitgrid(k):return ((np.arange(1<<k)[:,None]>>np.arange(k))&1).astype('f8')
def scan(A,B,U):
 # Fixed chunk size avoids an N x 65536 x 16 float64 intermediate.
 largest=np.zeros(len(A))
 for a in range(0,len(U),1024):
  t=U[a:a+1024]
  cross=t@B
  y=t@A.T
  v=-np.min(y.T+np.einsum('nmk,mk->nm',cross,t),axis=1)
  np.maximum(largest,v,out=largest)
 return largest
def checkscan(A,B,U,out):
 # Independent incremental subset construction verifies every row's maximum.
 # Cost outside timings. Linear, same-packet and mixed packet contributions are all retained.
 k=A.shape[1]
 for j in range(0,len(A),6):
  a=A[j:j+6];b=B[j:j+6]
  g=np.zeros((len(a),1))
  for col in range(k):
   cross=b[:,:col,col]+b[:,col,:col]
   delta=a[:,col]+b[:,col,col]
   g=np.column_stack((g,g+delta[:,None]+cross@U[:1<<col,:col].T))
  np.testing.assert_allclose(-g.min(1),out[j:j+len(a)],rtol=2e-10,atol=1e-9)
def case(sz,n,t,loops,label):
 p0=0;seed=62001;assert TASK=='massive'
 h=t-1;bank=taskbank(seed);ppath=O/f'plans_{seed}.npz';plans=load_plans(ppath);assert len(plans)==24
 inp=O/'main'/f'{seed}_{p0:02d}.npz'
 archived=b.load(inp);assert pdigest(inp)==json.loads(inp.with_suffix('.json').read_text())['sha']
 a=links()[1];r=np.concatenate([a[j] for j in range(max(n//24,1))])
 if n==12:
  rng=np.random.default_rng(1789)
  ids=np.sort(np.stack([rng.permutation(x) for x in np.arange(24).reshape(3,8)]).T.ravel()[:n])
  r=r[ids]
 assert r.shape==(n,24,10)
 hist=r[:,:h];masks=r[:,h];idx=int(np.argmax(masks.sum(1)))
 packets=[Packet.parse(b.encode(q,i),i)for i,q in enumerate(plans[:h],1)]
 plan=plans[h];frames=b.encode(plan,t);raw=Packet.parse(frames,t);raw.equal(plan)
 C=bank.C[t];w=bank.weight
 base=b.initial(n,bank)
 for j,q in enumerate(packets[:-1]):base=q.forward(base,hist[:,j])
 e=dict(size=sz,n=n,t=t,history=h,seed=seed,link=p0,loss=100*(1-hist.mean()),phase=label)
 rows=[];ktrace=[]
 for i in range(-2,loops):
  gc.collect()
  stamp=[clock()]
  # Fully reconstruct from recovered bitmaps in one case; steady-state in the other.
  if label=='rebuild':
   st=b.initial(n,bank)
   for j,q in enumerate(packets):st=q.forward(st,hist[:,j])
  else:st=packets[-1].forward(base,hist[:,-1])
  pre=st[0]+RHO*st[1];stamp.append(clock())
  y=reverse(packets,hist,raw,C);stamp.append(clock())
  z=snapshot(plan,y,raw,C,w);stamp.append(clock())
  check(z,plan,pre,raw,C,w);stamp.append(clock())
  _,_,wire,_,_,_=serial(plan,t,frames,z,4);stamp.append(clock())
  one=readone(wire,t,masks[idx],tuple(u[idx] for u in st));stamp.append(clock())
  assert z.metrics['unresolved_selected_groups']==0 and sum(map(len,wire))+len(wire)*28==8432
  dig=hashlib.sha256(b''.join(wire)).hexdigest()
  if n==24:assert dig==archived['wirehash'][h,4],(n,t,dig,archived['wirehash'][h,4])
  else:assert 1<=len(z.labels)<=12
  if i<0:continue
  tm=np.diff(stamp)/1e6;keys=('state_ms','projection_ms','fit_ms','test_ms','serialize_ms','receiver_ms')
  rec=dict(**e,run=i+1,unique=len(z.p.label),groups=len(z.labels),peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
           screens=int(z.metrics['screenings']),center_ms=tm[:5].sum(),**dict(zip(keys,tm)),wire=dig,
           nraw_bytes=n*h*10//8,adapter_cache_bytes=st[0].nbytes+st[1].nbytes,
           projected_bytes=z.p.x.nbytes,projected_unique=len(z.p.x),receiver_pkts=int(masks[idx].sum()))
  assert len(set(m['wire'] for m in rows+[rec]))==1
  rows.append(rec)
 print('PIPELINE',sz,n,t,label,len(rows),round(np.median([row['center_ms']for row in rows]),3),flush=True)
 if label=='steady' and t==22:
  order=np.array([4,8,10,12,16]);np.random.default_rng(20261222+n).shuffle(order)
  for k in map(int,order):
   U=bitgrid(k)
   for i in range(-2,loops):
    tic=clock();A,B,sizes=trials(z,plan,w,k);tic2=clock()
    out=scan(A,B,U);tic3=clock()
    if i==-2:checkscan(A,B,U,out);ref=out
    np.testing.assert_array_equal(out,ref)
    if i<0:continue
    ktrace.append(dict(**e,run=i+1,k=k,masks=len(U),evaluations=n*len(U),chunks=min(len(U),1024),counts='-'.join(map(str,sizes)),
         candidate_max=max(out),coefficient_ms=(tic2-tic)/1e6,enumerate_ms=(tic3-tic2)/1e6,
         peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
         tile_bytes=n*min(1024,len(U))*k*8,coeff_bytes=A.nbytes+B.nbytes,mask_bytes=U.nbytes))
   print('SCAN',sz,n,k,round((tic3-tic2)/1e6,2),round(out.max(),4),flush=True)
 return rows,ktrace,pdigest(ppath),pdigest(inp)
def run(pilot):
 name=os.environ['CSIZE'];label=('pilotkernel_' if pilot else 'runtime_')+name
 if (xlog.OUT/(label+'.json')).exists():return
 rows=[];trace=[]
 for n in ([24,96] if pilot else [12,24,48,96]):
  for t in ([22] if pilot else [14,22,24]):
   for tag in (['steady']if pilot else ['steady','rebuild']):
    info,y,f,g=case(name,n,t,1 if pilot else 20,tag)
    rows+=info;trace+=y
 assert len({(r['n'],r['t'],r['wire'])for r in rows})==len(set((r['n'],r['t'])for r in rows))
 xlog.write(label,dict(stages=rows,kernels=trace),dict(application=pdigest(Path(__file__)),targets=f,panel=g,
      threads=settings,host_cpu_count=os.cpu_count(),cpu_ids=sorted(os.sched_getaffinity(0)),sources={str(m.__name__):pdigest(Path(m.__file__)) for m in [b,qd,dual,sys.modules["rules"],sys.modules["panels"]]}))
if __name__=='__main__':
 settings={k:int(os.environ[k]) for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')}
 print('THREADS/CODE',settings,b.__file__,O,flush=True)
 assert max(settings.values())<=2
 os.sched_setaffinity(0,{sorted(os.sched_getaffinity(0))[-1]})
 run('pilot' in sys.argv)
