"""Audit budget-matched learning. Recompute from the prefixes of matched cohorts.
The cap includes calibration, initialization, headers, uplink and feedback.
All recorded accuracy and macro-F1 values use percent. Deltas are percentage points.
"""
from verify import *
from collections import defaultdict
TAGS=METHODS+['low']
def metrics(yy,p,v,ce,k):
 scorecheck(yy,p[None,:],v[None,:],k,ce[None,:])
 return 100*v[0],100*v[1],v[2]
def run(root,scripts,out,phase,models,tasks):
 global_src=js(root/'rank_choice.json')
 p=global_src['bytes'];assert p==2560
 inputs=[];rows=[];table=[];diff=[]
 for x,t in itertools.product(models,tasks):
  ref=Trial(root,scripts,x,t)
  home=root/'totalcap'/x/t
  idents={};cost=set();valid={};raw={};caps={}
  k=SPEC[t][0]
  def get(m,seed,idx,kind):
   f=home/kind/f'{m}_{seed}_{idx}.npz'
   meta=js(f.with_suffix('.json'))
   assert meta['phase']==kind and meta['sha']==digest(f)
   for a,b in meta['codes'].items():
    assert (digest(root/a) if a=='rank_choice.json' else ref.hashcode(a))==b
   z=readz(f);q=ref.getfile('val',seed,m,idx)
   sig=digest(q)
   assert sig==z['reference']==js(q.with_suffix('.json'))['sha']
   r=readz(q,['roster','readout','rates','server','vy','cost','cont','final']+(['fits']if m=='fedotab' else []))
   src=js(root/'readout'/x/t/f'{seed}.json')
   usrc=src['bytes']
   ref.accounting(r,m,usrc)
   for key,v in [('method',m),('seed',seed),('size',x),('task',t),('idx',idx)]:
    assert meta[key]==v==z[key]
   assert z['rate']==ref.plan['rates'][m][idx]
   assert z['roster']==r['roster']==idents.setdefault(seed,str(r['roster']))
   assert z['readout']==r['readout']==src['shared'] and np.array_equal(z['vy'],r['vy'])
   stop=int(z['stop']);cap=int(z['cap'])
   assert 0<stop<360 and z['cost'][8]<=cap<z['next_cost'][8]
   assert caps.setdefault(m,stop)==stop
   cost.add(cap)
   assert np.array_equal(z['server'],r['server'][:stop])
   assert np.array_equal(z['cost'],r['cost'][stop-1]) and np.array_equal(z['next_cost'],r['cost'][stop])
   head=(1536 if x=='q15' else 2048)
   common=padded(head*128+2048*128+(head*(k+2)+k)*4)+padded(usrc)
   assert cap==common+padded(8*32*33//2)+360*(8432+8*padded(p))+12*1031+348*1054
   if kind=='val':
    assert not {'ty','test','tce','tpred'}&set(z)
    vv=metrics(z['vy'],z['vpred'],z['valid'],z['vce'],k)
    valid[m,seed,idx]=meta['sha']
    inputs.append(dict(model=x,task=t,method=m,seed=seed,idx=idx,rate=z['rate'].item(),round=stop,
      cap=cap,used=int(z['cost'][8]),next_cost=int(z['next_cost'][8]),valid=vv[0],f1=vv[1],ce=vv[2],sha=meta['sha']))
   return z
  n=0
  for m in METHODS:
   by=defaultdict(int)
   for idx,sd in itertools.product(range(7),SEEDS):
    f=home/'val'/f'{m}_{sd}_{idx}.json'
    if phase=='scan' and not f.exists():continue
    z=get(m,sd,idx,'val')
    by[idx]+=int((z['vy']==z['vpred']).sum())
    n+=1
   if phase=='scan':continue
   label=home/'choice'/(m+'.json')
   lock=js(label)
   idx=int(np.argmax([by[h] for h in range(7)]))
   assert lock['full']==digest(ref.p)
   assert lock['choice']==idx and lock['correct']==list(by.values()) and lock['steps']==caps[m]
   assert len(lock['refs'])==42 and all(lock['refs'][f'{m}_{s}_{i}.npz']==valid[m,s,i] for s,i in itertools.product(SEEDS,range(7)))
   if phase!='summary':continue
   for sd in SEEDS:
    z=get(m,sd,idx,'held')
    old=readz(home/'val'/f'{m}_{sd}_{idx}.npz')
    for key in old:assert np.array_equal(z[key],old[key])
    assert z['lock']==digest(label)
    raw[m,sd]=z
  print(x,t,'verified',n,'/378',caps,'cap',cost,flush=True)
  assert len(cost)<=1
  if phase!='summary':continue
  assert n==378
  cap=cost.pop()
  full=js(ref.p)
  for sd in SEEDS:
   f=root/'lowlift'/x/t/'held'/(str(sd)+'.npz')
   j=js(f.with_suffix('.json'));u=readz(f)
   assert j['sha']==digest(f) and j['rate_lock']==digest(ref.p) and j['choice']==digest(root/'rank_choice.json')
   assert u['cost'][-1,8]==cap and u['roster']==idents[sd]
   best=full['choice']['fedtwincast']
   z=dict(ty=u['ty'],vy=u['vy'],vpred=u['vpred'][-1],test=u['test'][-1],valid=u['valid'][-1],
     tce=u['tce'],tpred=u['tpred'][-1],stop=360,idx=best,rate=ref.plan['rates']['fedtwincast'][best],
     cost=u['cost'][-1])
   raw['low',sd]=z
   for m in TAGS:
    a=raw[m,sd];expense=a['cost']
    assert np.array_equal(a['ty'],z['ty']) and np.array_equal(a['vy'],z['vy'])
    assert expense[4:8].sum()==expense[-1]<=cap
    acc,f1,ce=metrics(a['ty'],a['tpred'],a['test'],a['tce'],k)
    rows.append(dict(model=x,task=t,method=m,seed=sd,idx=int(a['idx']),rate=float(a['rate']),round=int(a['stop']),
      cap=cap,total=int(expense[8]),init=int(expense[4]),up=int(expense[5]),down=int(expense[6]),ack=int(expense[7]),
      unused=cap-int(expense[8]),valid=100*a['valid'][0],test_acc=acc,test_f1=f1,test_ce=ce))
  look={}
  for m in TAGS:
   rr=[q for q in rows if (q['model'],q['task'],q['method'])==(x,t,m)]
   assert [q['seed']for q in rr]==SEEDS
   g={s:rr[0][s] for s in ['model','task','method','idx','rate','round','cap']}
   look[m]={}
   for field in list(rr[0])[8:]:
    v=look[m][field]=np.array([q[field]for q in rr])
    put(g,field,v)
   table.append(g)
  for m in METHODS:
   row=dict(model=x,task=t,method=m,round=caps[m])
   for k1 in ['test_acc','test_f1','test_ce','total']:
    v=look['low'][k1]-look[m][k1]
    put(row,k1,v);row[k1+'_pos']=int(np.sum(v>0));row[k1+'_neg']=int(np.sum(v<0))
   diff.append(row)
 if phase!='scan':
  emit(out/'cap_grid.csv',inputs)
 if phase=='summary':
  for a,b in [('runs',rows),('summary',table),('differences',diff)]:emit(out/('cap_'+a+'.csv'),b)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('phase',choices=['scan','grid','summary'])
 p.add_argument('analysis',type=Path);p.add_argument('--scripts',type=Path);p.add_argument('--output',type=Path)
 p.add_argument('--tasks',nargs='+',choices=TASKS,default=TASKS);p.add_argument('--models',nargs='+',choices=MODELS,default=MODELS)
 a=p.parse_args()
 assert __debug__
 run(a.analysis,a.scripts or a.analysis.parent/'scripts',a.output,a.phase,a.models,a.tasks)
