"""Predeclared side-channel packing ablation on the same fixed target matrices.
An exploratory extension. It never changes the training trajectory or any original result.
"""
from endpoint import *
import local_projection as lp,dual,bands,argparse
NAMES=['baseline','fedtwincast','local_projection','mixed','active_bands','band_copy','band_joint']
def signs():
 return {q:sha(S/q)for q in ['endpoint.py','train.py','bands.py','detail.py','iv.py','protocol.json','endpoint.json']}
def project(X,spec,tags,obs,model,C):
 Y,lower,offered,updates=lp.sweep(X,spec,tags,obs,model.weight)
 exact=wb(X-C,model.weight)-wb(Y-C,model.weight)
 assert np.min(exact-lower)>=-1.e-8 and (exact>=0).all()
 return Y
def render(frames,t,g,y,slots,other):
 a,b1,s,c,stats=bands.replay(frames,t)
 assert a==g and b1==y and stats.sum()==41
 assert np.dot(stats,np.arange(9))==len(c)
 if other:
  # Decode only one packet out of ten, for each singleton. Identical group and base bytes.
  for j,p in enumerate(frames):
   rec=[None]*10;rec[j]=p
   a1,b2,w,v,_=bands.replay(rec,t)
   assert a1[j]==a[j] and b2[j]==b1[j]
   assert sum(q is not None for q in a1)==1
   assert all(np.all(z[2]==j) for z in w)
   assert sum(len(z[1])for z in w)==len(v)
 return s,c,stats
def linkcase(lo,bank,evalset,A,head,plans,master,check):
 w=bank.weight
 observed=master['masks'][lo,0].astype('i4')
 assert observed.shape==(24,24,10)
 recsrc=R/('comm/'+('c' if lo>=15 else 'g')+f'{lo-15 if lo>=15 else lo:02d}-n24.npz')
 recovered=ALL[np.load(recsrc)['history'].T].astype('i4')
 assert np.array_equal(recovered,observed[:,:13])
 state=b.initial(24,bank)
 assert np.array_equal(master['ack'][lo],payload(observed))
 history=[];notes=[];losses=[];digests=[];table=[];accepted=[];vols=[];effects=[]
 for t,other in enumerate(plans,1):
  target=bank.C[t];msg=b.encode(other,t);packet=Packet.parse(msg,t)
  assert digest_bits(msg)==master['wire'][lo,t-1,0]
  atoms,scalars=local_bytes(msg,target,t)
  local=[lp.embed(p,t,j,scalars) for j,p in enumerate(msg,1)]
  assert sum(len(u)+28 for u in local)==8432
  batch=[msg,msg,local,local,local,local,local]
  stats=np.zeros((3,9),'i4');stats[:,1]=41
  if t>=14:
   assert len(history)==len(notes)==t-1
   z=fit_deploy(other,history,packet,np.stack(notes,axis=1),target,w,state[0]+RHO*state[1])
   assert int(z.metrics['unresolved_selected_groups'])==0
   orig0,alt,gain,enabled,_,_=serial(other,t,msg,z,4)
   assert digest_bits(gain)==master['wire'][lo,t-1,4]
   assert np.array_equal(master['codes'][lo,t-1,4,z.labels],enabled)
   old=Packet.parse(orig0,t);new=Packet.parse(alt,t)
   extra=[lp.embed(p,t,j,scalars,True) for j,p in enumerate(gain,1)]
   ex0,ex1,s0=lp.receive(extra,t,True)
   assert ex0==orig0 and ex1==alt
   assert all(s0[r] in (lp.MISS,scalars[r])for r in scalars)
   n=sum(v!=lp.MISS for v in s0.values())
   stats[0,1]=n;stats[0,0]=41-n
   groups=list(map(int,z.labels));mask=np.zeros(len(groups),'?')
   # A strong control can use occupancy too, but leaves all gain values unchanged.
   base_occupied=dual.dual(msg,msg,groups,mask,t)
   active=bands.write(base_occupied,t,target,atoms)
   comb=bands.write(gain,t,target,atoms)
   s1,c1,stats[1]=render(active,t,orig0,orig0,True,check and t in (14,24))
   s2,c2,stats[2]=render(comb,t,orig0,alt,True,check and t in (14,24))
   batch=[msg,gain,local,extra,active,comb,comb]
  # Frame digest and packet lengths recorded before inserting the current observations.
  digests.append([digest_bits(frm)for frm in batch])
  lengths=np.array([[len(pkt)+28 for pkt in frm]for frm in batch])
  assert np.all(lengths==lengths[0]) and (lengths.sum(1)==8432).all()
  vols.append(lengths[0]);table.append(stats)
  actual=observed[:,t-1]
  history.append(packet)
  if t==13:notes=list(recovered.transpose(1,0,2))
  elif t>13:notes.append(actual)
  d=packet.forward(state,actual)
  y0=d[0]
  y2=project(y0,atoms,scalars,actual,bank,target)
  if t>=14:
   cache=old.forward(state,actual)
   assert all(np.array_equal(x,y) for x,y in zip(d,cache))
   y1=new.forward(state,actual)[0]
   y3=project(y1,atoms,s0,actual,bank,target)
   y4=project(y0,s1,c1,actual,bank,target)
   y5=project(y0,s2,c2,actual,bank,target)
   y6=project(y1,s2,c2,actual,bank,target)
  else:y1=y0;y3=y4=y5=y6=y2
  # The work copies of all arms are discarded, even if an extra projection is received.
  state=d
  xs=[y0,y1,y2,y3,y4,y5,y6]
  err=np.stack([wb(y-target,w) for y in xs])
  assert np.array_equal(err[:3],master['loss'][lo,t-1,[0,4,5]])
  assert np.isfinite(err).all() and np.all(err<=err[:1])
  losses.append(err)
 score=np.stack([evalset.scores(A,gpu32(bank.decode(x)),head) for x in xs]).astype('u1')
 assert np.array_equal(score[:3],master['pred'][lo,[0,4,5]])
 return np.stack(losses),score,np.array(digests),np.stack(table),np.stack(vols)
def run_once(seed,probe):
 start=time.perf_counter()
 place=C/'analysis'/('bands_probe' if probe else 'bands')/SZ/TASK
 place.mkdir(exist_ok=True,parents=True)
 p=place/f'{seed}.npz'
 ref=C/'analysis'/'endpoint'/SZ/TASK/f'{seed}.npz'
 meta=json.loads(ref.with_suffix('.json').read_text())
 assert sha(ref)==meta['sha'] and meta['rounds']==360 and meta['code']==sha(S/'endpoint.py')
 if p.with_suffix('.json').exists():
  j=json.loads(p.with_suffix('.json').read_text())
  assert j['sha']==sha(p) and signs()==j['scripts'] and j['reference']==meta['sha']
  return
 master=loadz(ref)
 d=Last(.142);ev=Metrics(d,3)
 bank,A,head,oracle,ticks,hashes,idx,source=build(seed,d,ev,360,meta['source_stage'])
 assert source==meta['source'] and np.array_equal(hashes,master['target_sha'])
 assert np.array_equal(oracle,master['oracle']) and np.array_equal(ev.y,master['y'])
 train,flags,_=links()
 plans=orig(bank,pre_prior(train))
 cells=b.load(R/'cell/radio.npz')
 print('REPLAY',SZ,TASK,seed,time.perf_counter()-start,flush=True)
 rows=[]
 for i in ([0,15] if probe else range(33)):
  plan=plans if i<15 else orig(bank,cells['prior'][i-15])
  rec=linkcase(i,bank,ev,A,head,plan,master,i in (0,15));rows.append(rec)
  if i%5==0:print('SIDE',SZ,TASK,seed,i,round(time.perf_counter()-start,1),flush=True)
 loss,pred,wire,counts,sizes=[np.stack(x) for x in zip(*rows)]
 q=p.with_suffix('.part')
 with q.open('wb') as f:
  np.savez_compressed(f,methods=NAMES,loss=loss,pred=pred,wire=wire,counts=counts,per_packet=sizes,
    ticks=ticks,target_sha=hashes,ty=ev.y.astype('u1'),oracle=oracle)
 q.replace(p)
 stamp(p.with_suffix('.json'),dict(size=SZ,task=TASK,seed=seed,probe=probe,sha=sha(p),reference=sha(ref),
    source=source,scripts=signs(),seconds=time.perf_counter()-start))
 print('END_BANDS',SZ,TASK,seed,loss.shape,np.round(loss[:,13:].mean((0,1,3)),6),flush=True)
if __name__=='__main__':
 cli=argparse.ArgumentParser()
 cli.add_argument('seed',type=int,choices=SEEDS)
 cli.add_argument('--probe',action='store_true')
 args=cli.parse_args()
 run_once(args.seed,args.probe)
