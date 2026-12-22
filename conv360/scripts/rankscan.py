"""Screen packet budgets on development records only, full downlink."""
from rankpush import *
D0=DIR/'rankdev'/SZ/TASK
def cases():
 return {f'{label}{i}':(Spectral(*p),lr)
         for label,p in [('a',(4,2,0.)),('b',(4,2,.6)),('c',(4,2,1.)),
                         ('d',(5,2,.6)),('e',(8,1,.6)),('f',(2,4,.6))]
         for i,lr in enumerate((.004,.012))}
def develop(seed,items):
 assert seed in SEEDS
 d=Last(.14)
 bank,A,B,head,(owner,active,batches)=prep_long(d,seed,360)
 view=Joint(d,seed,Branch(*PARS['branch']),False)
 valid=Record(d,2,True)
 assert not view.held
 cache={};roster=hashfields(owner,active,batches)
 for name in items:
  tic=time.perf_counter()
  sel,rate=cases()[name]
  p=D0/str(seed)/(name+'.npz')
  codes={**book(),'uplink.py':sha(S/'uplink.py'),'rankpush.py':sha(S/'rankpush.py'),'rankscan.py':sha(Path(__file__))}
  if p.with_suffix('.json').is_file():
   r=json.loads(p.with_suffix('.json').read_text())
   assert r['sha']==sha(p) and r['codes']==codes
   continue
  com=RankPush(B,rate,sel)
  current=B;sig=[];vals=[];pred=[];ticks=[]
  for t,(ix,batch) in enumerate(zip(active,batches),1):
   delta=view.local(A,head,current.repeat(8,1,1),batch)
   current=com.push(rate*sched(t,'decay'),delta,ix)
   sig.append(hasher(take(current)))
   if t in [24,60,120,180,240,300,336,342,348,354,360]:
    v,o,_=valid.evaluate(view,A,current,head)
    ticks.append(t);vals.append(v);pred.append(o)
  accuracy=np.array(vals)[-5:,0].mean()
  r=dict(ticks=ticks,valid=vals,vpred=np.array(pred,dtype='u1'),vy=valid.y.astype('u1'),
    energy=com.metrics,server=sig,uplink=com.comm)
  assert np.isfinite(r['energy']).all() and len(com.comm)==len(sig)==360
  assert (np.array(r['vpred'])==r['vy']).mean()==np.mean(np.array(vals)[:,0]) or np.isclose((r['vpred']==r['vy']).mean(),np.mean(np.array(vals)[:,0]))
  p.parent.mkdir(parents=True,exist_ok=True)
  f=p.with_suffix('.part')
  with f.open('wb') as fp:np.savez_compressed(fp,**r)
  f.replace(p)
  z=dict(model=SZ,task=TASK,seed=seed,trial=name,spec=vars(sel),lr=rate,performance=accuracy,
    uplink_bytes=com.code.amount,basis_bytes=0,
    sha=sha(p),codes=codes,roster=roster,elapsed=time.perf_counter()-tic,peak=torch.cuda.max_memory_reserved())
  stamp(p.with_suffix('.json'),z)
  print('RANKSCAN',SZ,TASK,name,rate,round(accuracy*100,4),com.code.amount,z['basis_bytes'],round(z['elapsed'],2),z['peak']//2**20,flush=True)
 print('END_RANKSCAN',SZ,TASK,seed,items,flush=True)
if __name__=='__main__':develop(int(sys.argv[1]),sys.argv[2:] or list(cases()))
