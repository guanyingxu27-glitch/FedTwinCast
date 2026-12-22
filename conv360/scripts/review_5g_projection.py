"""Re-evaluate the unmodified local projection control on the 3B gNB panels.
Reuse only the same pre-existing broadcast datagrams, not a re-fitted generator.
"""
from inference import *
import review_sync as audit
import sys,os,gc,time
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
plan=audit.S/'review_5g_plan.json';cfg=json.loads(plan.read_text())
src=Path('/dev/shm/ftc-verify-input')
def run(d,sd):
 name=f'q30_{TASK}_{sd}'
 fp=audit.OUT/f'projection_{name}.npz'
 ts=fp.with_suffix('.json')
 if ts.exists():
  info=json.loads(ts.read_text())
  assert info['sha']==pdigest(fp)and info['entry']==pdigest(Path(__file__))
  return
 t0=time.perf_counter()
 fn=src/f'verify_inputs_{name}.npz'
 y=json.loads(fn.with_suffix('.json').read_text());assert y['sha']==pdigest(fn)
 assert y['size']=='q30' and y['task']==TASK and int(y['seed'])==sd
 assert y['model']==pdigest(O/f'intent_a_{sd}.npz') and y['filters']==pdigest(O/f'sens_intent_{sd}.npz')
 bank=taskbank(sd);held=Dataset(d,bank,3)
 with np.load(fn,allow_pickle=False)as data:
  assert np.array_equal(data['weight'],bank.weight)and np.array_equal(data['target'],bank.C[14:])
  radio=data['received'].astype('i4');wire=data['wire']
 assert len(radio)==cfg['profiles'] and np.array_equal(radio,links()[1])
 archive=[]
 for t,v in enumerate(wire,1):
  frames=decodewire(v);groups,codes=local_bytes(frames,bank.C[t],t)
  offered=[lp.embed(f,t,j,codes)for j,f in enumerate(frames,1)]
  assert sum(map(len,offered))+280==8432
  archive.append((Packet.parse(frames,t),groups,codes,offered))
 out=[];errs=[];details=[];official=[];gap=0.;usage=[]
 for panel,mask in enumerate(radio):
  st=b.initial(24,bank);eff=[];history=[];samples=[];old=[];counts=[]
  for t,(pkt,groups,codes,offered)in enumerate(archive,1):
   m=mask[:,t-1];st=pkt.forward(st,m)
   loc,floor,offers,changes=lp.sweep(st[0],groups,codes,m,bank.weight)
   base=wb(st[0]-bank.C[t],bank.weight)
   delta=wb(loc-bank.C[t],bank.weight)-base
   assert np.max(delta+floor)<1.e-8
   eff.append(np.stack([base,delta,floor]));counts.append([offers,changes])
   if t in cfg['versions']:
    pred,det=held.score(loc,t)
    before=held.score(st[0],t)[0];old.append(before)
    history.append(det);samples.append(pred)
    for ix in [0,11,23]:
     sub=[v if sent else None for v,sent in zip(offered,m[ix])]
     left,_,got=lp.receive(sub,t)
     fresh=lp.sweep(st[0][ix:ix+1],lp.grouped(left,t),got,m[ix:ix+1],bank.weight)[0]
     diff=float(np.max(np.abs(loc[ix]-fresh[0])))
     assert diff<1.e-10
     gap=max(gap,diff)
  out.append(samples);details.append(history);errs.append(eff);official.append(old);usage.append(counts)
 assert len(out)==15
 tmp=fp.with_suffix('.stage')
 with tmp.open('wb')as f:
  np.savez_compressed(f,version=cfg['versions'],pred=out,detail=details,y=held.y,receiver=held.who,identity=held.idx,reference=official,
         base_difference_bound=errs,usage=usage,bytes_per_version=8432)
 tmp.replace(fp)
 meta=dict(entry=pdigest(Path(__file__)),protocol=pdigest(plan),plan=pdigest(audit.plan),sha=pdigest(fp),source=y['sha'],size='q30',task=TASK,seed=sd,
           lp=pdigest(Path(lp.__file__)),gap=gap,seconds=time.perf_counter()-t0)
 tmp.write_text(json.dumps(meta,sort_keys=True));tmp.replace(ts);print('PANEL',name,gap,round(meta['seconds'],2),flush=True)
if __name__=='__main__':
 assert os.environ['CSIZE']=='q30'and TASK in cfg['tasks']
 d=Last(float(os.getenv('FRACTION','.135')))
 for sd in cfg['seeds'][:1 if 'one'in sys.argv else None]:
  run(d,sd)
  gc.collect();torch.cuda.empty_cache()
 print('END_5G',TASK,flush=True)
