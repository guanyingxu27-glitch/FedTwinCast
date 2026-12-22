"""Freeze one message format for all six model/task pairs before compression tests.
Development on initialization, training, and validation data only. No held-out scores.
"""
from pathlib import Path
import argparse,json,hashlib,numpy as np,itertools,math
def sha(q):
 with q.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main(root,out):
 schemes={name:dict(k=k,bits=b,residual=r) for name,k,b,r in [
 ('a',4,2,0.),('b',4,2,.6),('c',4,2,1.),('d',5,2,.6),('e',8,1,.6),('f',2,4,.6)]}
 scores={a:[] for a in schemes};cost={};records={};source={}
 for x,t in itertools.product(['q15','q30'],['massive','clinc','banking']):
  ref=None
  for a,s in schemes.items():
   frame=s['k']*(128+256*s['bits'])
   cost[a]=frame
   points=[]
   for i,lr in enumerate([.004,.012]):
    name=a+str(i)
    q=root/'rankdev'/x/t/'62001'/(name+'.npz')
    rec=json.loads(q.with_suffix('.json').read_text())
    assert rec['sha']==sha(q) and rec['trial']==name and rec['seed']==62001
    assert rec['model']==x and rec['task']==t and rec['spec']==s and rec['lr']==lr
    assert rec['uplink_bytes']==frame and rec['basis_bytes']==0
    assert 0<frame<=3200
    if ref is None:ref=rec['roster']
    assert ref==rec['roster']
    for k,v in rec['codes'].items():assert source.setdefault(k,v)==v
    with np.load(q,allow_pickle=False) as z:
     assert not {'test','ty','tpred','held'}&set(z.files)
     assert len(z['server'])==360==len(z['uplink'])
     assert np.all(z['ticks'][-5:]==[336,342,348,354,360])
     assert np.isfinite(z['energy']).all() and np.isfinite(z['valid']).all()
     val=(z['vpred']==z['vy']).mean(-1)
     assert np.array_equal(val,z['valid'][:,0])
     p=float(val[-5:].mean());assert p==rec['performance']
    points.append(p)
    records[q.relative_to(root).as_posix()]=rec['sha']
   scores[a].append(max(points))
 mean={k:math.fsum(v)/6 for k,v in scores.items()}
 selected=min(mean,key=lambda a:(-mean[a],cost[a],a))
 data=dict(result=selected,scheme=schemes[selected],bytes=cost[selected],grid=schemes,
           dev=mean,records=records,codes=source,
           rule='For each cell take the better of two common pilot rates; average the six cells. Ties: fewer payload bytes, then lexical order. Use the same selection in every cell. The full ten-packet trials retain the matching uncompressed rate.')
 assert len(records)==72
 raw=(json.dumps(data,sort_keys=True,allow_nan=False,indent=2)+'\n').encode()
 out.parent.mkdir(exist_ok=True,parents=True)
 if out.exists():assert out.read_bytes()==raw
 else:
  with out.open('xb') as f:f.write(raw)
 print(selected,schemes[selected],cost[selected],mean,sha(out))
if __name__=="__main__":
 p=argparse.ArgumentParser()
 p.add_argument('analysis',type=Path);p.add_argument('selection',type=Path)
 q=p.parse_args();main(q.analysis,q.selection)
