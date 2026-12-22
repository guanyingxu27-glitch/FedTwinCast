"""Reconstruct held-out gNB and cellular schedules with original decoder inputs.
Run after tools/stage.py. Uses only NumPy and Python's standard library.
Pass a separate original CellReplay measurement archive (see ATTRIBUTION.md).
No corpus, service credentials, or GPU is used for this step.
"""
import argparse,hashlib,sys,json,zipfile
from pathlib import Path
import numpy as np
HOME=Path(__file__).resolve().parent.parent
def parts(a):return [list(a.shape),a.dtype.str,hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()]
def total(a):return hashlib.sha256(json.dumps(a,sort_keys=True).encode()).hexdigest()
def prior(k):
 S=24
 base=np.zeros(len(k)-S+1,'i4');P=[]
 for j in range(S):
  v=k[j:j+len(base)]
  joint=np.bincount(base*11+v,minlength=132).reshape(12,11)/len(base)
  support=.999*joint.sum(0)+.001/11
  prob=joint+.0001*support[None,:]
  P.append(prob/prob.sum(1,keepdims=True))
  base=np.where(v>0,v,np.where(base>0,11,0)).astype('i4')
 return np.stack(P)
def reconstruct(top,archive):
 assert __debug__ and top.parent!=top and (top/'.fedtwincast').is_file()
 assert hashlib.sha256(archive.read_bytes()).hexdigest()=='1c69bfec9bea73814c56304ddd166c9975bbbd642e5d64428a06f6e57f395be3'
 sys.path.insert(0,str(top/'src'))
 import feedback as fb,cell_inputs as ci
 assert fb.ROOT.resolve()==top
 (top/'comm').mkdir(exist_ok=True)
 (top/'cell').mkdir(exist_ok=True)
 keys=['name','mask','train','hardware']
 with np.load(HOME/'conv360/links24.npz',allow_pickle=False) as inp:
  panels={k:inp[k] for k in keys}
 assert total({k:parts(panels[k]) for k in keys})=='47fdf6fef6638da92f93bab262da57f1342287cdf8d744f1dd578b0caf03ce8b'
 src=top/'data/panels.npz'
 assert hashlib.sha256(src.read_bytes()).hexdigest()=='b890b4a6ece855684fe8d45abefa9d102fb4316e827630a8fd8c7bfa97bdc2ea'
 with np.load(src,allow_pickle=False) as fixed:assert all(np.array_equal(fixed[k],panels[k])for k in panels)
 for p,m in enumerate(panels['mask']):
  r=fb.audit(m.transpose(1,0,2),[128],f'g{p:02d}-n24',True)
  assert r['tests'][0]['values'][11]['feasible']
 lens=np.array([56+192*np.array(ci.PAID),56+192*np.array(ci.FULL),56+34*np.array([26]*6+[25]*4)])
 opp=np.array([ci.opportunities(v)for v in lens])
 data={k:[]for k in ['tag','delays','deadline','mask','prior','ix']}
 with zipfile.ZipFile(archive) as z:
  files=sorted(n for n in z.namelist() if n.endswith('/down-delay-light-pdo'))
  assert len(files)==6
  for n in files:
   tag=n.rsplit('/',1)[0]
   down=ci.table(z,n,10);up=ci.table(z,tag+'/up-delay-light-pdo',1)
   length=min(down.when[-1],up.when[-1])
   fit=np.arange(0,int(.2*length)-1000,1000,dtype='i8')
   edges=np.linspace(int(.25*length),int(length)-1,25,dtype='i8')
   assert min(np.diff(edges))>=24000
   time=(edges[:-1]+edges[1:]-24000)[:,None]//2+np.arange(24)*1000
   seen,h0=ci.service(down,fit);observed,h1=ci.service(down,time)
   assert h0.max()+1<h1.min()
   for ms in (25,30,40):
    p=len(data['tag'])
    masks=(observed[...,opp]<=ms).transpose(2,0,1,3).astype('i4')
    assert np.array_equal(masks[0],masks[1])
    hist=(seen[...,ci.IX]<=ms).sum(-1).astype('i4')
    vals=(tag,observed,ms,masks,prior(hist),h1)
    for field,v in zip(data,vals):data[field].append(v)
    r=fb.audit(masks[0].transpose(1,0,2),[128],f'c{p:02d}-n24',True)
    assert r['tests'][0]['values'][11]['feasible']
 data={k:np.stack(v) for k,v in data.items()};data.update(sizes=lens,opportunities=opp)
 assert total({k:parts(data[k]) for k in ['mask','deadline','prior','sizes','tag']})=='13d6bd0041d83038a8f2a10c1aa22647cc6ff51b5b5cf912fe4ac95acc69edbe'
 np.savez_compressed(top/'cell'/'radio.npz',**data)
 out=[]
 for x,n in [('g',15),('c',18)]:
  for i in range(n):
   with np.load(top/'comm'/f'{x}{i:02d}-n24.npz',allow_pickle=False)as f:out.append(parts(f['history']))
 assert total(out)=='58f8f2b92e9073091738fe60b7643d59d6e74dde80dd19467efda77808483fa9'
 print('RECEIVER_HISTORIES_MATCH 15 + 18 panels')
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('work',type=Path)
 p.add_argument('cellreplay',type=Path)
 a=p.parse_args()
 reconstruct(a.work.resolve(),a.cellreplay)
