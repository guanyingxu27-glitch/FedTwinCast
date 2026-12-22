"""Locked packetized follow-up to shape_check. Read development records only
until the validation gate is met. Compare against both matched-rate identity
and the originally selected compressed-uplink method. Report every cell."""
from shape_check import get,table,sha
from verify import SPEC,scorecheck,padded,readz
import numpy as np, argparse, itertools, hashlib
from pathlib import Path
def check(root,out,phase):
 base=root/'packetshape'
 plan=get(root/'shape_choice.json')
 assert plan['rule']==plan['challenge']=='soft'
 assert all(sha(root/f)==v for f,v in plan['hashes'].items())
 assert get(root/'rank_choice.json')['scheme']==dict(k=4,bits=2,residual=1.)
 control=sha(root/'rank_choice.json')
 rows=[];mapping={};dat={};codes={}
 arms=['identity','shaped','frozen']
 seeds=list(range(62003,62007)) if phase!='held' else list(range(62001,62007))
 tasks=list(itertools.product(('q15','q30'),('massive','clinc','banking')))
 for (x,t),seed,m in itertools.product(tasks,seeds,arms):
  rule=plan['chosen'][x+'_'+t][1]
  assert rule==('soft0' if (x,t)==('q30','banking') else 'soft1')
  rate=(.004,.012)[int(rule[-1])]
  folder=(root/'lowlift'/x/t if m=='frozen' else base/x/t/m)
  p=folder/'val'/(str(seed)+'.npz')
  if phase=='scan' and not p.with_suffix('.json').exists():continue
  q=get(p.with_suffix('.json'))
  assert q['size']==x and q['task']==t and q['phase']=='val' and q['seed']==seed
  assert q['choice']==control and q['sha']==sha(p)
  for k,g in q['source'].items():assert codes.setdefault(k,g)==g
  z=readz(p)
  if m=='frozen':
   lk=root/'triallock'/x/(t+'.json')
   assert q['idx']==get(lk)['choice']['fedtwincast'] and q['rate_lock']==sha(lk)
   rate=(.004,.002,.008,.001,.016,.0005,.032)[q['idx']]
  else:
   assert (q['arm'],q['rate'],q['rule'])==(m,rate,rule)
   assert q['plan']=='8f648a72404c1918113f6da683d3adb2d4a54dd7b718269043dca117f42ebedb'
   # The fixed study plan is embedded for reproduction. A fresh run may have
   # different hashes; the selected rule and every rate must still agree.
  assert not {'test','train','tce','ty','tpred'}.intersection(z)
  assert np.array_equal(z['ticks'],[336,342,348,354,360])
  scorecheck(z['vy'],z['vpred'],z['valid'],SPEC[t][0])
  assert z['rates'].shape==(360,) and abs(z['rates'].max()-rate)<1.e-12
  assert all(z[k].shape==(360,) and np.all(np.char.str_len(z[k])==64) for k in ['wire','server','uplink'])
  assert z['energy'].shape==(360,5) and np.isfinite(z['energy']).all()
  assert z['effects'].shape==(360,6) and not np.any(z['effects'][:,1:3])
  assert np.max(z['effects'][:,3])<=0 and z['payload_bytes']==2560
  cost=z['cost'];a=np.arange(1,361)
  assert np.array_equal(cost[:,1],a*8*2560)
  assert np.array_equal(cost[:,5],a*8*padded(2560))
  assert np.array_equal(cost[:,6],a*8432)
  assert np.array_equal(cost[:,8],cost[:,4:8].sum(1)) and cost[-1,7]==12*1031+348*1054
  # Load only manifest-backed, non-test variables when checking the reference.
  ref=root/'paired'/x/t/'val'/f'fedtwincast_{seed}_0.npz'
  assert get(ref.with_suffix('.json'))['sha']==sha(ref)
  pilot=readz(ref)
  assert all(np.array_equal(z[k],pilot[k]) for k in ('roster','vy','readout','sensitivity'))
  assert np.allclose(z['rates'],pilot['rates']*(rate/.004),rtol=1.e-13,atol=1.e-15)
  assert np.array_equal(cost[:,[0,2,3,4,6,7]],pilot['cost'][:,[0,2,3,4,6,7]])
  fields=(z['roster'].item(),z['vy'].tobytes(),cost.tobytes())
  assert mapping.setdefault((x,t,seed),fields)==fields
  u=z['valid'].mean(0)*[100,100,1]
  r=dict(model=x,task=t,seed=seed,method=m,rate=rate,acc=u[0],f1=u[1],ce=u[2],total=int(cost[-1,8]),sha=q['sha'])
  rows.append(r)
  dat[x,t,seed,m]=u
  if phase=='held':
   y=folder/'held'/(str(seed)+'.npz')
   a=get(y.with_suffix('.json'));h=readz(y)
   assert a['sha']==sha(y) and a['source']==q['source']
   for field,item in z.items():
    assert np.array_equal(item,h[field][-5:] if field in ('ticks','valid','vpred') else h[field])
   scorecheck(h['ty'],h['tpred'],h['test'],SPEC[t][0])
   scorecheck(h['ty'],h['tpred'][-1],h['test'][-1],SPEC[t][0],h['tce'])
   aa,bb,cc=h['test'][-1]*[100,100,1]
   r.update(test_acc=aa,test_f1=bb,test_ce=cc,held_sha=a['sha'])
 print('paired uploads',len(rows),'of',len(tasks)*len(seeds)*len(arms))
 if phase=='scan':return
 assert len(rows)==len(tasks)*len(seeds)*len(arms)
 gate=[];pairs=[]
 for ref in ['identity','frozen']:
  aaa=[]
  for (x,t),sd in itertools.product(tasks,range(62003,62007)):
   dif=dat[x,t,sd,'shaped']-dat[x,t,sd,ref]
   aaa.append(dif)
   pairs.append(dict(model=x,task=t,seed=sd,ref=ref,acc=dif[0],f1=dif[1],ce=dif[2]))
  acc,f1,ce=np.mean(aaa,axis=0)
  print('shaped minus',ref,'accuracy, macro-F1, loss',acc,f1,ce)
  gate.append(bool(acc>=.10 and ce<0. and f1>=0.))
 print('allow secondary held', all(gate))
 if phase=='held':assert all(gate)
 table(out/'packetshape_seeds.csv',rows);table(out/'packetshape_pairs.csv',pairs)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('phase',choices=['scan','confirm','held']);p.add_argument('root',type=Path);p.add_argument('out',type=Path)
 a=p.parse_args();check(a.root,a.out,a.phase)
