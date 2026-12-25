if not __debug__:raise SystemExit('Run with assertions enabled')
from pathlib import Path
import numpy as np,hashlib,json,sys
root=Path(sys.argv[1]).resolve()
plan=Path(__file__).with_name('protocol.json')
param=json.loads(plan.read_bytes())
dest=Path(sys.argv[2]).resolve()
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def sig(u):return hashlib.sha256(np.ascontiguousarray(u).tobytes()).hexdigest()
def unhex(mat):
 return np.frombuffer(bytes.fromhex(''.join(mat.flatten())),'u1').reshape(*mat.shape,32)
assert digest(root/'analysis/masks360.npz')==param['masks']
for size in param['models']:
 records={}
 for task in param['tasks']:
  methods=root/'locks'/f'{size}_{task}.json'
  lock=json.loads(methods.read_bytes())
  idx=lock['picks']['fedtwincast']
  for seed in param['seeds']:
   train=root/f'runs/{size}/{task}/select/fedtwincast_{seed}_{idx}.npz'
   assert lock['files'][train.name]==digest(train)
   for i in range(15):
    f=root/f'wire/{size}/{task}/transfer/s{seed}_p{i:02d}.npz'
    key=f'{task}_{seed}_{i:02d}'
    m=json.loads(f.with_suffix('.json').read_bytes())
    assert m['sha']==digest(f) and m['rounds']==360 and m['rate_lock']==digest(methods) and m['mask_source']==param['masks']
    assert m['phase']=='transfer' and m['script']==digest(root/'scripts/transfer.py') and m['protocol']==lock['protocol']
    with np.load(f,allow_pickle=False) as v:
     assert v['panel']==i and v['seed']==seed and v['task']==task and v['model']==size and v['idx']==idx
     assert list(v['method'])==['baseline','mean','full','singleton','fedtwincast']
     assert np.array_equal(*v['target'].T) and not v['unresolved'].any()
     on=v['on'][:,[3,4]]
     assert np.all((on>=0)&(on<1024)) and not on[:13].any()
     hashes=np.asarray([m['sha'],m['script'],m['rate_lock'],str(v['roster']),sig(v['lr']),sig(v['active']),sig(v['feedback']),sig(v['ty']),sig(v['ticks']),sig(v['loss'][:,[0,3,4]]),sig(v['tpred'][1:]),sig(v['last'][[0,3,4]])])
     records[key+'_hash']=unhex(hashes)
     records[key+'_target']=unhex(v['target'][:,0])
     records[key+'_wire']=unhex(v['wire'][:,[0,3,4]])
     records[key+'_codes']=on.astype('u2')
     records[key+'_idx']=idx
 out=dest/(size+'_actions.npz')
 assert len(records)==1350
 if out.exists():
  with np.load(out)as x:assert set(x.files)==set(records)and all(np.array_equal(x[k],v) for k,v in records.items())
 else:np.savez_compressed(out,**records)
 print(size,out.stat().st_size,digest(out))
