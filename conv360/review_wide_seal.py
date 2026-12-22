"""Freeze the seven-rate grid separately for each backbone and task using validation rows only.
The held-out pass may run only for the rate identified by a matching file.
"""
from review_inventory import *
from collections import Counter
import sys
S=Z/'scripts'
eqplan=S/'review_wide_plan.json'; eqcode=S/'review_wide.py'
eq=load(eqplan)
assert fingerprint(eqplan).startswith('9925202cfaca')
assert fingerprint(eqcode).startswith('c689a9904e68')
registered={(r.model,r.task,r.method,r.seed):r for r in pd.read_csv(RF/'results_journal_seeds.csv',usecols=['model','task','method','seed','sha']).itertuples()}
def rates(m):return [plan['fixed'][m]*v for v in eq['multipliers']]
def clean(q,t,m,head):
 return {locked(q,t,m),plan['fixed'][m]}|({.002,.004,.008}if (q,t)==('q30','massive')and m in ('fedtwincast','right')else set())
def addr(md,q,t,head,sd,m,lr):return B/md/q/t/head/f'{sd}_{m}_{round(lr*1000000)}.npz'
import review_equal_seal as prefix
def location(q,t,head,sd,m,i,testing=False):
 if i<3:return prefix.location(q,t,head,sd,m,i,testing)
 lr=rates(m)[i]
 if head=='multi' and m in M[:8] and not testing:return E/'paired'/q/t/'val'/f'{m}_{sd}_{i}.npz'
 if head=='multi'and lr==locked(q,t,m):return origref(registered[q,t,m,sd])
 if lr in clean(q,t,m,head):return addr('cross',q,t,head,sd,m,lr)
 return addr('wideh' if testing else 'widev',q,t,head,sd,m,lr)
def lockname(q,t):return S/f'wide_lock_{q}_{t}.json'
def inputs(q,t):
 for head,m,i,sd in itertools.product(plan['heads'],M,range(7),plan['seeds']):
  yield (head,m,i,sd),location(q,t,head,sd,m,i)
def inspect(q,t,brief=False):
 print(q,t,flush=True)
 req=list(inputs(q,t))
 print('source',Counter(p.relative_to(E).parts[1]if p.is_relative_to(B)else p.relative_to(E).parts[0] for k,p in req))
 missing=[p for k,p in req if not p.is_file() or not p.with_suffix('.json').is_file()]
 if missing:
  print('pending',len(missing),Counter(p.relative_to(E).parts[1] for p in missing))
  if not brief:return
 roster={};labels=set();readouts={};sources=[];tallies={};fingerprints={}
 for (head,m,i,sd),p in req:
  if p in missing:continue
  lr=rates(m)[i];meta=load(p.with_suffix('.json'))
  assert fingerprint(p)==meta['sha'] and (meta['size'],meta['task'],meta['seed'])==(q,t,sd)
  with np.load(p,allow_pickle=False)as a:
   assert list(a['ticks'][-5:])==eq['ticks'] and len(a['server'])==360
   assert np.allclose(a['rates'][:24],lr,atol=1e-14,rtol=0),(p,a['rates'][:3],lr)
   if p.is_relative_to(B):
    assert meta['plan']==fingerprint(PP) and meta['head']==head and meta['method']==m and meta['rate']==lr
    assert meta['selection']==fingerprint(selection(q,t))
    if p.is_relative_to(B/'gridv'):
     assert meta['secondary']==fingerprint(prefix.eqplan) and meta['permit'] is None and meta['codes'][prefix.eqcode.name]==fingerprint(prefix.eqcode)
    if p.is_relative_to(B/'widev'):
     assert meta['secondary']==fingerprint(eqplan) and meta['permit'] is None and meta['codes'][eqcode.name]==fingerprint(eqcode)
     assert not {'test','tpred','tce','ty'}.intersection(a.files)
   if m in family[1:]:assert len(a['wire'])==360 and int(a['cost'][-1,6])==360*8432
   assert roster.setdefault(sd,str(a['roster']))==str(a['roster'])
   assert readouts.setdefault((head,sd),str(a['readout']))==str(a['readout'])
   y=a['vy'].astype('i4');labels.add(h(y.tobytes()))
   v=a['vpred'][-5:]
   assert v.shape==(5,len(y))
   np.testing.assert_allclose(a['valid'][-5:,0],(v==y).mean(1),atol=1e-12,rtol=0)
   hits=int((v==y).sum());n=5*len(y)
   tallies[head,m,i,sd]=hits
   sources.append(dict(model=q,task=t,head=head,method=m,index=i,seed=sd,rate=lr,count=hits,total=n,
     validation=p.relative_to(CR).as_posix(),digest=meta['sha'],roster=str(a['roster']),readout=str(a['readout']),
     server=h(a['server'].tobytes()),pred=h(v.tobytes())))
   fingerprints[p.relative_to(CR).as_posix()]=meta['sha']
 assert len(labels)==1
 if missing or brief:return
 assert len(tallies)==840 and len(fingerprints)==840
 record={'protocol':fingerprint(eqplan),'source':fingerprint(eqcode),'pair':[q,t],'rates':{},'leader':{},'inputs':h(json.dumps(fingerprints,sort_keys=True).encode())}
 for head in plan['heads']:
  record['rates'][head]={}
  for m in M:
   hits=[sum(tallies[head,m,k,sd]for sd in plan['seeds'])for k in range(7)]
   j=int(np.argmax(hits))
   record['rates'][head][m]=dict(choice=j,lr=rates(m)[j],hits=hits,n=n*6,extra=location(q,t,head,plan['seeds'][0],m,j,True).is_relative_to(B/'wideh'))
  record['leader'][head]=max(external,key=lambda m:max(record['rates'][head][m]['hits']))
 out=lockname(q,t)
 if out.exists():assert record==load(out)
 else:
  with out.open('x',encoding='utf8',newline='\n')as stream:json.dump(record,stream,ensure_ascii=True,sort_keys=True,indent=1)
 save(pd.DataFrame(sources),'wider_entries_'+q+'_'+t)
 print('locked',out.name,fingerprint(out)[:16],record['leader'],'new held',sum(v['extra'] for z in record['rates'].values()for v in z.values())*6)
if __name__=='__main__':
 a=argparse.ArgumentParser()
 a.add_argument('--dry',action='store_true')
 a.add_argument('--model',choices=plan['size'],nargs='+',default=plan['size'])
 a.add_argument('--task',choices=plan['tasks'],nargs='+',default=plan['tasks'])
 args=a.parse_args()
 for q,t in itertools.product(args.model,args.task):inspect(q,t,args.dry)
