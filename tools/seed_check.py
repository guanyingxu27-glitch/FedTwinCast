"""Fixed-task sensitivity after all method choices. No training or further selection.

Run after strong.py, optionally adding the completed transport checks with --cap.
The selection of the competitor is repeated within every subset and resample.
Seed-only intervals hold the benchmark items and fixed training choices fixed.
No interval here compensates for reusing evaluation items during development.
"""
import argparse,csv,itertools,math
from pathlib import Path
import numpy as np
from verify import SEEDS,MODELS,TASKS
DATA=('acc','f1','ce')
public=['ffa','flex','rot','fedex','fedotab','fedsb']
def rows(root,name):
 with (root/(name+'.csv')).open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def write(root,label,batch):
 assert batch and len({tuple(row) for row in batch})==1
 with (root/('seed_'+label+'.csv')).open('w',encoding='utf-8-sig',newline='')as f:
  a=csv.DictWriter(f,fieldnames=batch[0]);a.writeheader();a.writerows(batch)
 print(label,len(batch))
def run(out,cap):
 assert list(SEEDS)==list(range(62001,62007))
 # Collapse permutations into occupancy patterns, but use all multiplicities.
 ids=np.array(list(itertools.product(range(6),repeat=6)))
 choices=np.stack([(ids==k).sum(1)for k in range(6)],1)
 unique,mults=np.unique(choices,axis=0,return_counts=True)
 assert len(mults)==462 and mults.sum()==46656
 pairs=['strong']+(['transport'] if cap else [])
 records=[];subsets=[];totals=[]
 def stats(x):
  assert x.shape==(462,)
  values=np.repeat(x,mults)
  a,b=np.percentile(values,[2.5,97.5])
  return dict(conditional_low=a,conditional_high=b)
 for table in pairs:
  pts=rows(out,table+'_seeds')
  cells=rows(out,table+'_envelope')
  item={(p['model'],p['task'],p['method'],int(p['seed'])):p for p in pts}
  assert len(item)==len(pts)
  for arm in (['fedtwincast','low','shaped','single']+(['tuned'] if any(z['method']=='tuned' for z in pts) else [])+(['dual'] if any(z['method']=='dual' for z in pts)else []) if table=='strong'else ['low']):
   for scope in (['augmented','all'] if table=='strong' else ['formats']):
    ref=public+['sb16']
    if scope=='all':ref=ref+['avg','right']
    if scope=='formats':ref=ref+[m+'4'for m in public]+[m+'16'for m in public if m!='fedsb']
    assert len(ref)==len(set(ref))
    root=dict(source=table,variant=arm,comparison=scope)
    accum={k:[]for k in DATA}
    for x,t in itertools.product(MODELS,TASKS):
     key=dict(**root,model=x,task=t)
     one=[z for z in cells if (z['model'],z['task'],z['variant'],z.get('comparison',scope))==(x,t,arm,scope)]
     assert len(one)==1
     for field,tag,direction in zip(DATA,['margin','f1_gap','loss_gap'],[1,1,-1]):
      score=np.array([[float(item[x,t,m,sd][field])for sd in SEEDS]for m in ref+[arm]])
      assert np.all(np.isfinite(score))
      def dif(weights):
       a=score@np.asarray(weights,dtype='f8').T
       b=(a[:-1]*direction).argmax(0)
       return a[-1]-np.take_along_axis(a[:-1],b[None],axis=0)[0],b
      gap,win=dif(np.full((1,6),1./6))
      dg=gap[0];assert abs(float(one[0][tag])-dg)<1.e-8
      d0,solo=dif(np.eye(6))
      loo,b=dif((1.-np.eye(6))/5)
      fix,peer=dif(np.array([[0,0,.25,.25,.25,.25]]))
      boot,_=dif(unique/6.)
      for i,sd in enumerate(SEEDS):
       subsets.append(dict(**key,metric=field,seed=sd,individual=d0[i],peer=ref[solo[i]],without=loo[i],without_peer=ref[b[i]]))
      correct=direction*d0
      rec=dict(**key,metric=field,peer=ref[win[0]],effect=dg,better=int(sum(correct>1.e-10)),
               tied=int(sum(abs(correct)<=1.e-10)),worse=int(sum(correct< -1.e-10)),
               min_without=loo.min(),max_without=loo.max(),last_four=fix[0],**stats(boot))
      assert rec['better']+rec['tied']+rec['worse']==6
      records.append(rec)
      accum[field].append((dg,loo,boot,fix[0],direction))
    for field,values in accum.items():
     assert len(values)==6
     ef,without,draws,last4,direction=map(np.array,zip(*values))
     za=without.mean(0)
     r=dict(**root,metric=field,effect=ef.mean(),favorable=int(sum(ef*direction>0)),
            robust=int(sum((without*direction).min(1)>0)),min_without=za.min(),max_without=za.max(),
            last_four=last4.mean(),**stats(draws.mean(0)))
     totals.append(r)
     if field=='acc':print(table,arm,scope,*[round(r[k],5)for k in ('effect','favorable','robust','conditional_low','conditional_high','last_four')])
 write(out,'conditional',records);write(out,'sensitivity',subsets);write(out,'equal_weight',totals)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('results',type=Path);p.add_argument('--cap',action='store_true')
 a=p.parse_args()
 if not __debug__:raise RuntimeError('Keep assertions enabled')
 run(a.results,a.cap)
