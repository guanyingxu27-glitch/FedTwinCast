"""Final-round paired diagnosis on measured-link replay. Does not fit a model."""
from pathlib import Path
import csv, json, hashlib, io, sys
import numpy as np
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'results'
TABLE=ROOT/'tables'/'readout'
def pairs(arm):
 valid=arm in ('original','shared','low','shaped')
 assert valid and __debug__
 for x in ('q15','q30'):
  for t in ('massive','clinc','banking'):
   v=DATA/'analysis'/('view_radio'if arm=='shared'else arm+'_radio')/x/t if arm!='original'else DATA/'wire'/x/t/'transfer'
   paths=sorted(v.glob('s6200?_p??.npz'))
   assert len(paths)==90,(x,t,len(paths))
   for p in paths:
    raw=p.read_bytes();meta=json.loads(p.with_suffix('.json').read_text(encoding='utf8'))
    assert hashlib.sha256(raw).hexdigest()==meta['sha']
    with np.load(io.BytesIO(raw),allow_pickle=False) as part:
     labels=part['ty'];n=len(labels);a=part['last'];pred=part['tpred'][-1]
     assert a.shape==(5,n) and np.array_equal(a[[0,4]],pred)
     assert part['ticks'][-1]==360 and tuple(part['method'][[0,4]])==('baseline','fedtwincast')
     losses=part['loss'][-1];z=losses[4]-losses[0]
     assert z.shape==(24,) and np.max(z)<=0
     order=np.random.default_rng(1789).permutation(n);owner=np.empty(n,'i4');owner[order]=np.arange(n)%24
     before=pred[0]==labels;after=pred[1]==labels
     def count(idx):return np.bincount(owner[idx],minlength=24)
     gains=count(after&~before);costs=count(before&~after);changes=count(pred[0]!=pred[1])
     total=np.bincount(owner,minlength=24)
     assert total.sum()==n and total.max()-total.min()<=1
     assert np.all(changes>=gains+costs)
     assert np.array_equal(gains-costs,count(after)-count(before))
     seed=int(p.name[1:6]);panel=int(p.name[8:10])
     assert seed==int(part['seed']) and panel==int(part['panel'])
     for i in range(24):
      yield dict(arm=arm,model=x,task=t,seed=seed,link=panel,receiver=i,requests=int(total[i]),parameter_delta=float(z[i]),raw_correct=int(count(before)[i]),working_correct=int(count(after)[i]),fixed=int(gains[i]),lost=int(costs[i]),net=int(gains[i]-costs[i]),changed=int(changes[i]))
def summary(v):
 s=[q for q in v if q['parameter_delta']<0]
 k=dict(paths=len(v),reduced=len(s),improved=sum(q['net']>0 for q in s),same=sum(q['net']==0 for q in s),worse=sum(q['net']<0 for q in s),
        identical=sum(q['changed']==0 for q in s),fixed=sum(q['fixed']for q in s),lost=sum(q['lost']for q in s),tied_changed=sum(q['net']==0 and q['changed']>0 for q in s),
        requests=sum(q['requests']for q in s),unchanged_param_but_modified=sum(q['parameter_delta']==0 and q['changed']>0 for q in v))
 assert k['reduced']==k['improved']+k['same']+k['worse'] and k['same']==k['identical']+k['tied_changed']
 return k
def report(arm):
 v=list(pairs(arm));d=summary(v)
 assert len({tuple(q[a]for a in ('model','task','seed','link','receiver'))for q in v})==12960
 with (TABLE/(arm+'_radio_methods.csv')).open(encoding='utf-8-sig') as f:
  data,=[q for q in csv.DictReader(f)if q['method']=='fedtwincast']
 assert (int(data['last_improved']),int(data['last_task_drops']))==(d['reduced'],d['worse'])
 print(arm,d,flush=True)
 return v,[dict(arm=arm,model=x,task=t,**summary([i for i in v if (i['model'],i['task'])==(x,t)]))for x,t in sorted(set((i['model'],i['task'])for i in v))]+[dict(arm=arm,model='all',task='all',**d)]
def save(name,rows):
 p=TABLE/(name+'.csv')
 t=io.StringIO();w=csv.DictWriter(t,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
 data=t.getvalue().encode('utf-8-sig')
 assert p.resolve()==p
 if p.exists():assert p.read_bytes()==data
 else:
  with p.open('xb')as f:f.write(data)
if __name__=='__main__':
 pts=[];stats=[]
 for a in (['original'] if '--preview' in sys.argv else ['original','shared','low','shaped']):
  rows,sums=report(a);pts+=rows;stats+=sums
 if '--record' in sys.argv:
  assert len(pts)==51840 and len(stats)==28
  save('terminal_changes',pts)
  save('terminal_summary',stats)
