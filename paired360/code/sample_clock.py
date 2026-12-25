if not __debug__:raise SystemExit('Run with assertions enabled')
from pathlib import Path
import sys,os,hashlib,json
import numpy as np
base=Path('/root/tmc190/paired360');folder=base/'clock_inputs'
version=np.array([14,30,60,90,120,150,180,210,240,270,300,330,360])
folder.mkdir(exist_ok=True)
size=os.environ['CSIZE']
def sig(f):return hashlib.sha256(f.read_bytes()).hexdigest()
for task in ['banking','clinc','massive']:
 path=base/'results'/size/task/'s62001_p00.npz';source=path.with_suffix('.bench.npz')
 if not path.with_suffix('.json').exists():continue
 dst=folder/(size+'_'+task+'.npz')
 if dst.with_suffix('.json').exists():assert json.loads(dst.with_suffix('.json').read_text())['sha']==sig(dst);continue
 data=json.loads(path.with_suffix('.json').read_text())
 assert data['sha']==sig(path)and data['code']==sig(base/'code/paired.py')
 with np.load(source)as q, np.load(path)as z, np.load(base/'sealed'/(size+'_actions.npz'))as k:
  assert np.array_equal(q['version'],np.arange(1,361))
  digest=k[task+'_62001_00_wire']
  assert all(hashlib.sha256(u.tobytes()).digest()==expected.tobytes() for u,expected in zip(q['base'],digest[:,0]))
  np.savez_compressed(dst,frames=q['base'],C=q['C'][version-1],w=q['w'],t=version,wire=digest[version-1],loss=z['loss'][version-1])
 dst.with_suffix('.json').write_text(json.dumps(dict(task=task,size=size,panel=0,seed=62001,code=sig(Path(__file__)),sha=sig(dst),run=sig(path),source=data['source'],input=sig(source)),sort_keys=True))
 print(dst.name,dst.stat().st_size,flush=True)
