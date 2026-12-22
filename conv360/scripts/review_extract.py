"""Export the original input bytes and fixed proposals for an independent decision audit.
Does not compute a candidate decision. No test texts, device identifiers or hidden states exported.
"""
from panels import *
import review_sync as rk
def create(sd,limit=15):
 size=os.environ['CSIZE'];name=f"verify_inputs_{size}_{TASK}_{sd}"+('_preview' if limit<15 else '')
 f=rk.OUT/(name+'.npz');m=f.with_suffix('.json')
 if m.exists():
  assert pdigest(f)==json.loads(m.read_text())['sha']
  return
 bank=taskbank(sd);w=bank.weight;C=bank.C[14:]
 plan=O/f'plans_{sd}.npz'
 plans=load_plans(plan);assert len(plans)==24
 messages=[b.encode(plan,t)for t,plan in enumerate(plans,1)]
 raw=np.stack([np.frombuffer(b''.join(k),dtype='u1')for k in messages])
 assert raw.shape==(24,8152)
 coords=np.array([len(a)for a in messages[0]])
 assert all(np.array_equal(coords,[len(a)for a in j])for j in messages)
 paths={};packets=[];held=[];summ=[];inputs=links()[1][:limit]
 for i in range(limit):
  p=O/'main'/f'{sd}_{i:02d}.npz';x=json.loads(p.with_suffix('.json').read_text());assert x['sha']==pdigest(p)
  paths[str(i)]=pdigest(p)
  with np.load(p)as z:
   cols=str(z['event_columns']).split()
   assert cols[:9]==['t','label','subset','reference','baseline','mean','full','single','strict']
   e=z['events'][:,:9].copy();assert np.isfinite(e).all() and np.array_equal(e,e.astype('i4'))
   held.append(np.column_stack((np.full(len(e),i),e)).astype('u2'))
   packets.append(z['fit'].copy())
 # Ground truth and choice tags kept apart from all solver inputs. Access only AFTER computing every sign.
 tar=f.with_suffix('.stage')
 with tar.open('wb')as handle:
  np.savez(handle,wire=raw,counts=coords,truth=np.concatenate(held,axis=0),
           fits=np.stack(packets),target=C,weight=w,received=inputs.astype('u1'))
 tar.replace(f)
 meta=dict(size=size,task=TASK,seed=sd,plan=rk.dig(rk.plan),model=pdigest(O/f'intent_a_{sd}.npz'),
           packets=pdigest(plan),filters=pdigest(O/f'sens_intent_{sd}.npz'),source=paths,
           benchmark=pdigest(Path(__file__)),radio=pdigest(ROOT/'data/panels.npz'),sha=pdigest(f))
 tmp=m.with_suffix('.stage');tmp.write_text(json.dumps(meta,sort_keys=True));tmp.replace(m)
 print('INPUT',name,len(paths),sum(map(len,held)),pdigest(f)[:12],flush=True)
if __name__=='__main__':
 if 'preview' in sys.argv:create(62001,1)
 else:
  for sd in range(62001,62007):create(sd)
