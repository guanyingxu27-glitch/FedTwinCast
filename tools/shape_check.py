"""Inspect the registered two-stage screen. No training, no evaluation split."""
import numpy as np, math, hashlib, json, csv, argparse, itertools
from pathlib import Path
def sha(q):
 with q.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def get(p):return json.loads(p.read_bytes())
def table(q,rows):
 q.parent.mkdir(exist_ok=True,parents=True)
 with q.open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def check(root,out,phase):
 names=['ce','ridge','white','flat','prior','gate','blend','soft']
 args=[(0.,0.,False,0.),(0.,0.,False,.004),(.25,-.5,False,0.),(4.,-.5,False,0.),(.25,.25,False,0.),(1.,.5,True,0.),(.25,-.5,False,.004),(4.,-.5,False,.004)]
 rules={n:dict(zip(('scale','power','align','shrink'),a))for n,a in zip(names,args)}
 obs={};hashes={};rows=[];rat={};use={};code={}
 jobs=list(itertools.product(('q15','q30'),('massive','clinc','banking')))
 base=root/'shapeprobe'
 def load(x,t,sd,tag):
  n,ix=tag[:-1],int(tag[-1])
  p=base/x/t/str(sd)/(tag+'.npz')
  if phase=='scan' and not p.with_suffix('.json').exists():return
  z=get(p.with_suffix('.json'));lr=(.004,.012)[ix]
  assert (z['model'],z['task'],z['seed'],z['lr'],z['trial'],z['rule'])==(x,t,sd,lr,tag,rules[n])
  assert z['spec']==dict(k=4,bits=2,residual=1.) and z['uplink_bytes']==2560 and z['basis_bytes']==0
  assert z['sha']==sha(p)
  for f,d in z['codes'].items():assert code.setdefault(f,d)==d
  hashes[p.relative_to(root).as_posix()]=z['sha']
  with np.load(p,allow_pickle=False) as a:
   assert set(a.files)=={'server','ticks','valid','vy','vpred','energy','uplink'}
   assert len(a['server'])==len(a['uplink'])==360
   assert np.isfinite(a['valid']).all() and np.isfinite(a['energy']).all()
   assert np.array_equal(a['ticks'][-5:],[336,342,348,354,360])
   acc,f1,ce=a['valid'][-5:].mean(0)
   assert np.array_equal((a['vpred']==a['vy']).mean(-1),a['valid'][:,0])
   assert abs(acc-z['performance'])<1e-12
   ref=(z['roster'],hashlib.sha256(a['vy'].tobytes()).hexdigest())
   assert use.setdefault((x,t,sd),ref)==ref
   if n=='ce' and sd==62001:
    file=root/'rankdev'/x/t/str(sd)/('c'+str(ix)+'.npz')
    assert sha(file)==get(file.with_suffix('.json'))['sha']
    with np.load(file,allow_pickle=False) as b:
     for key in a.files:assert np.array_equal(a[key],b[key])
   rows.append(dict(model=x,task=t,seed=sd,rule=n,rate=lr,acc=100*acc,f1=100*f1,ce=ce,sha=z['sha']))
   obs[x,t,sd,tag]=(100*acc,100*f1,ce)
 for x,t in jobs:
  for n,k in itertools.product(names,'01'):load(x,t,62001,n+k)
 if phase=='scan':
  print('pilot',len(rows),'/96',len(use),'cells');return
 assert len(obs)==96
 def mean(z):return np.array([math.fsum(v)/len(v)for v in zip(*z)])
 v={}
 for n in names:
  vals=[]
  for x,t in jobs:
   k=rat[x,t,n]=max((0,1),key=lambda k:obs[x,t,62001,n+str(k)][0])
   vals.append(obs[x,t,62001,n+str(k)])
  v[n]=mean(vals)
 rank=sorted(names,key=lambda n:-v[n][0])
 winner=rank[0]
 challenger=rank[0] if rank[0]!='ce' else rank[1]
 picked={x+'_'+t:[n+str(rat[x,t,n]) for n in ('ce',challenger)] for x,t in jobs}
 rec=dict(rule=winner,challenge=challenger,chosen=picked,scores={n:list(v[n]) for n in names},hashes=hashes.copy(),source=code.copy())
 text=(json.dumps(rec,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
 q=root/'shape_choice.json'
 if q.exists():assert q.read_bytes()==text
 else:
  assert phase=='choose'
  with q.open('xb')as f:f.write(text)
 print('development',[(n,*(round(f,5)for f in v[n])) for n in rank])
 print('independent seed plan',picked,sha(q)[:12])
 if phase=='confirm':
  r=[];gate=[];pair=[]
  for sd in [62001,62002]:
   both=[]
   for x,t in jobs:
    k,j=picked[x+'_'+t]
    if sd==62002:load(x,t,sd,k);load(x,t,sd,j)
    va,vb=obs[x,t,sd,k],obs[x,t,sd,j]
    dif=np.subtract(vb,va);both.append(dif)
    pair.append(dict(model=x,task=t,seed=sd,rule=j,ref=k,acc=dif[0],f1=dif[1],ce=dif[2]))
   acc,f1,ce=mean(both)
   gate.append(bool(acc>=.1 and ce<0.))
   print('paired',sd,challenger,acc,f1,ce,gate[-1])
  print('qualify',all(gate) and winner!='ce')
  table(out/'shape_paired.csv',pair)
 table(out/'shape_grid.csv',rows)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('phase',choices=['scan','choose','confirm']);p.add_argument('root',type=Path);p.add_argument('out',type=Path)
 a=p.parse_args();check(a.root,a.out,a.phase)
