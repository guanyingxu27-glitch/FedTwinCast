"""Development experiment on the cost and information retained in uploads.
Runs only on the calibration, adaptation and validation partitions. The full
right factor is delivered so that training is the only source of differences.
"""
from uplink import *
import sys,itertools
D0=DIR/'upscan'/SZ/TASK
def cases():
 return {
   'pc':(Choice(320,2,'pca'),.004),
   'p2':(Choice(320,2,'pca'),.012),
   'pp':(Choice(320,2,'pca','lift'),.004),
   'cl':(Choice(320,2,'class'),.004),
   'c2':(Choice(320,2,'class'),.012),
   'cp':(Choice(320,2,'class','lift'),.004),
   'rt':(Choice(320,2,'basis'),.004),
   'cl1':(Choice(512,1,'class'),.004),
   'cl4':(Choice(160,4,'class'),.004),
   'off':(Choice(320,2,'class','basis',0.),.004),
   'sg':(Choice(320,2,'class','basis',.6),.004),
   'cg':(Choice(320,2,'class','basis',.6),.001)}
def develop(seed,items):
 assert seed in SEEDS
 d=Last(.079)
 bank,A,B,head,(owner,active,batches)=prep_long(d,seed,360)
 view=Joint(d,seed,Branch(*PARS['branch']),False)
 valid=Record(d,2,True)
 assert not view.held
 cache={};roster=hashfields(owner,active,batches)
 for name in items:
  tic=time.perf_counter()
  sel,rate=cases()[name]
  p=D0/str(seed)/(name+'.npz')
  codes={**book(),'uplink.py':sha(S/'uplink.py'),'upscan.py':sha(Path(__file__))}
  if p.with_suffix('.json').is_file():
   r=json.loads(p.with_suffix('.json').read_text())
   assert r['sha']==sha(p) and r['codes']==codes
   continue
  key=(sel.span,sel.k)
  if key not in cache:cache[key]=select_basis(view,*key)
  com=Communicator(B,rate,sel,cache[key])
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
    uplink_bytes=com.code.amount,basis_bytes=len(com.msg),basis=hashlib.sha256(com.msg).hexdigest(),
    sha=sha(p),codes=codes,roster=roster,elapsed=time.perf_counter()-tic,peak=torch.cuda.max_memory_reserved())
  stamp(p.with_suffix('.json'),z)
  print('UPSCAN',SZ,TASK,name,rate,round(accuracy*100,4),com.code.amount,len(com.msg),round(z['elapsed'],2),z['peak']//2**20,flush=True)
 print('END_UPSCAN',SZ,TASK,seed,items,flush=True)
if __name__=='__main__':develop(int(sys.argv[1]),sys.argv[2:] or list(cases()))
