"""Bundle just the delivery data for matched all-device inference. Never touch training inputs."""
from panels import *
import review_sync as rk
def bundle(sd):
 tag='task30_'+os.environ['CSIZE']+'_'+TASK+'_'+str(sd)
 f=rk.OUT/(tag+'.npz');ts=f.with_suffix('.json')
 if ts.exists():return
 a={};x={};allp=[1,4,7,10,13,16];d={}
 for j in allp:
  p=O/'cell'/f'{sd}_{j:02d}.npz';g=O/'infer_cell'/p.name
  assert pdigest(p)==json.loads(p.with_suffix('.json').read_text())['sha']
  assert pdigest(g)==json.loads(g.with_suffix('.json').read_text())['sha']
  z=b.load(g);q=b.load(p)
  assert list(z['version'])==[8,16,24] and list(z['methods'])==['baseline','mean','full','singleton','fedtwincast','local_projection','svd_rs','mtdc_rs','tq_mse','complete']
  a[str(j)]=pdigest(p);x[str(j)]=pdigest(g)
  d[f'w{j}']=q['wire']
  d[f'u{j}']=q['wire2'][-1]
  d[f'l{j}']=z['detail'][-1,:,:,0]
  d[f'p{j}']=z['preds'][-1]
  if 'y'in d:assert np.array_equal(d['y'],z['y'])and np.array_equal(d['who'],z['receiver'])
  d['y']=z['y'];d['who']=z['receiver'];d['identity']=z['identity']
 p=O/'controls'/f'{sd}.json'
 meta=dict(model=os.environ['CSIZE'],task=TASK,seed=sd,profiles=allp,
  original_cell=a,original_inference=x,other=json.loads(p.read_text())['wire'],plan=rk.dig(rk.plan),
  radio=pdigest(ROOT/'cell/radio.npz'),intent=pdigest(O/'intent.npz'),bank=pdigest(O/f'intent_a_{sd}.npz'),
  filt=pdigest(O/f'sens_intent_{sd}.npz'),extract=pdigest(Path(__file__)))
 tmp=f.with_suffix('.stage')
 with tmp.open('wb')as ff:np.savez_compressed(ff,**d)
 tmp.replace(f);meta['sha']=pdigest(f)
 tmp.write_text(json.dumps(meta,sort_keys=True));tmp.replace(ts)
 print('EVAL_INPUT',tag,f.stat().st_size,flush=True)
if __name__=='__main__':
 for sd in range(62001,62007):bundle(sd)
