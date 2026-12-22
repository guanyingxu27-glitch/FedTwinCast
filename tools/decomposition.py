"""Fixed-rate validation decomposition. Each contrast changes ONE factor,
and every endpoint uses the same participants, steps and labels.
No use of test predictions and no selection among the measured seeds.
"""
from verify import *
from collections import defaultdict
order=['original','reference','down','uplink']
def collect(raw,out,scan):
 g=raw/'analysis'
 cases=[];table=[];diffs=[]
 for x,t in itertools.product(MODELS,TASKS):
  k=SPEC[t][0]
  paths=defaultdict(list)
  ready=[]
  for s in SEEDS:
   p1=raw/'runs'/x/t/'select'/f'right_{s}_0.npz'
   p2=g/'paired'/x/t/'val'/f'right_{s}_0.npz'
   p3=p2.parent/f'fedtwincast_{s}_0.npz'
   p4=g/'rankdev'/x/t/str(s)/'c0.npz'
   files=[p1,p2,p3,p4]
   if scan and any(not p.with_suffix('.json').is_file() for p in files):continue
   ready.append(s)
   data={}
   for arm,p in zip(order,files):
    nr=js(p.with_suffix('.json'));assert nr['sha']==digest(p)
    assert nr['seed']==s and nr.get('size',nr.get('model'))==x and nr['task']==t
    row=readz(p)
    assert not {'ty','test','tpred'}&set(row)
    assert len(row['server'])==360
    if arm=='original': roster=nr['roster'];y=row['vy'];lr=row['rates']
    assert nr['roster']==roster and np.array_equal(y,row['vy'])
    assert len(row['valid'])>=5 and np.array_equal(row['ticks'][-5:],[336,342,348,354,360])
    if arm=='uplink':
     assert nr['lr']==.004 and nr['spec']==dict(k=4,bits=2,residual=1.)
     assert nr['uplink_bytes']==2560 and len(row['uplink'])==360
    else:
     assert nr['rate']==.004 and row['lr0']==.004 and np.array_equal(lr,row['rates'])
    scorecheck(y,row['vpred'],row['valid'],k)
    tr=row['valid'][-5:]
    a,b,c=np.mean(tr,axis=0)
    data[arm]=np.array([100*a,100*b,c])
    paths[arm].append(data[arm])
    cases.append(dict(model=x,task=t,arm=arm,seed=s,lr=.004,acc=100*a,f1=100*b,ce=c,roster=roster,sha=nr['sha']))
  print(x,t,ready,flush=True)
  if scan:continue
  assert ready==SEEDS
  for arm in order:
   entry=dict(model=x,task=t,arm=arm)
   for name,q in zip(['acc','f1','ce'],np.stack(paths[arm]).T):put(entry,name,q)
   table.append(entry)
  for a,b in [('reference','original'),('down','reference'),('uplink','reference')]:
   row=dict(model=x,task=t,arm=a,ref=b)
   for name,q in zip(['acc','f1','ce'],(np.stack(paths[a])-np.stack(paths[b])).T):
    put(row,name,q)
    row[name+'_win']=int(np.sum(q<0) if name=='ce' else np.sum(q>0))
   diffs.append(row)
 if scan:return
 assert len(cases)==144
 for name,rows in [('summary',table),('seeds',cases),('contrasts',diffs)]:emit(out/('attribution_'+name+'.csv'),rows)
 for a in order:
  print(a,np.round(np.mean([[r[k]for k in ['acc','f1','ce']]for r in table if r['arm']==a],0),5))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('root',type=Path);p.add_argument('--scan',action='store_true');p.add_argument('--output',type=Path)
 a=p.parse_args()
 assert __debug__
 collect(a.root,a.output,a.scan)
