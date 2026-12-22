"""Replication on new training seeds using only prior seven-rate validation decisions.
Run without arguments only when complete; --audit does not report performance.
"""
from review_wide_seal import *
from review_measures import multiple,dsummary,bootmax,rowCI,metrics,early
from math import comb
spec=S/'review_repeat_plan.json';stand=S/'review_repeat.py'
des=load(spec);n2=des['seeds']
assert n2==list(range(62301,62307)) and set(n2).isdisjoint(plan['seeds'])
assert fingerprint(spec).startswith('e0441afd73fb') and fingerprint(stand).startswith('3f3ab68511b5')
assert all(fingerprint(S/k)==sha for k,sha in des['original_files'].items())
def raw(f):
 z=load(f.with_suffix('.json'))
 assert fingerprint(f)==z['sha'] and z['plan']==fingerprint(S/'review_plan.json') and z['secondary']==fingerprint(eqplan)
 return z
def panel(q,t,audit=False):
 where=B/'repeat'/q/t
 warmup=[];rows=[];checkpoints=[]
 pr=lockname(q,t)
 lr=load(pr)if pr.exists()else None
 if lr:
  assert lr['protocol']==fingerprint(eqplan) and lr['source']==fingerprint(eqcode) and lr['pair']==[q,t]
  prev=pd.read_csv(RT/f'wider_entries_{q}_{t}.csv')
  assert len(prev)==840 and h(json.dumps(dict(zip(prev.validation,prev.digest)),sort_keys=True).encode())==lr['inputs']
  for head in des['heads']:
   for m in M:
    hh=lr['rates'][head][m]
    z=prev[(prev['head']==head)&(prev.method==m)]
    assert len(z)==42 and set(z.seed)==set(plan['seeds'])
    assert z.groupby('index')['count'].sum().tolist()==hh['hits']
    assert np.argmax(hh['hits'])==hh['choice'] and hh['lr']==rates(m)[hh['choice']]
   assert lr['leader'][head]==max(external,key=lambda m:max(lr['rates'][head][m]['hits']))
 checks={}
 for n in n2:
  p=where/'init'/f'{n}_warm_1000000.npz'
  if audit and not p.is_file():continue
  meta=raw(p)
  assert meta['driver']==fingerprint(stand) and meta['inputs']==des['original_files'] and meta['study']==fingerprint(spec)
  assert meta['settings']==fingerprint(E/'shared_range'/q/t/'selection.json')
  with np.load(p,allow_pickle=False) as a:
   init,dev,test=[json.loads(a[k].tobytes())for k in ('receipt','inputs','held')]
   assert h(a['receipt'].tobytes())==meta['initialization']
   assert h(a['inputs'].tobytes())==init['dev'] and h(a['held'].tobytes())==init['test']
  for r in (meta,init,dev,test):assert (r['size'],r['task'],r['seed'])==(q,t,n)
  assert init['plan']==meta['study'] and init['selection']==meta['settings'] and test['lock']==init['primary']
  assert not dev['held'] and dev['role']==[0,1,2] and test['held'] and test['role']==[0,3]
  assert test['shared']==dev['shared'] and test['source_sha']==dev['source_sha'] and dev['feature']!=test['feature']
  assert checks.setdefault('inputs',init['inputs'])==init['inputs']
  manifest=dict(model=q,task=t,seed=n,receipt=meta['sha'],source=init['files'][f'source_{n}.npz'],client=init['files'][f'intent_a_{n}.npz'],
   calibration=init['files'][f'sens_intent_{n}.npz'],shared=dev['shared'],development=dev['feature'],test=test['feature'],queries=init['inputs'])
  warmup.append(manifest)
  if not lr:continue
  for head,m in itertools.product(des['heads'],M):
   setting=lr['rates'][head][m]
   step=setting['lr']
   p=where/head/f'{n}_{m}_{round(step*1000000)}.npz'
   if audit and not p.is_file():continue
   m1=raw(p)
   assert m1['selection']==meta['settings'] and m1['permit']==fingerprint(pr) and m1['codes'][eqcode.name]==fingerprint(eqcode)
   assert (m1['size'],m1['task'],m1['seed'],m1['method'],m1['head'],m1['rate'],m1['rounds'],m1['mode'])==(q,t,n,m,head,step,360,'repeat')
   key=dict(model=q,task=t,seed=n,head=head,method=m)
   with np.load(p,allow_pickle=False) as a:
    verifyacc(a)
    assert int(a['seed'])==n and str(a['method'])==m and str(a['head'])==head and float(a['lr0'])==a['rates'][0]==step
    assert a['ticks'].shape==(66,) and a['ticks'][-1]==360 and np.array_equal(a['ticks'][-5:],eq['ticks'])
    assert a['server'].shape[0]==360 and a['us'].shape==(360,) and str(a['roster'])==m1['roster']
    for k in ['owner','active','batches','roster']:
     dig=h(a[k].tobytes())
     assert checks.setdefault((k,n),dig)==dig
    for k in ('ticks','ty','vy'):
     dig=h(a[k].astype('i4').tobytes());assert checks.setdefault(k,dig)==dig
    readout=str(a['readout']);assert checks.setdefault(('descriptor',head,n),readout)==readout
    assert checks.setdefault(('cost',head,m),h(a['cost'].tobytes()))==h(a['cost'].tobytes())
    if m in ('low','shaped'):
     assert len(a['uplink'])==360 and np.isfinite(a['energy']).all()
     zeros=len(a['zero_groups']);small=len(a['small_groups'])
     peak=a['small_groups'][:,-1].max(initial=0)
     assert peak<2**-25
    else:zeros=small=peak=0
    validated=dict(acc0_count=int((a['tpred'][0]==a['ty']).sum()),correct=int((a['tpred'][-1]==a['ty']).sum()),
        held_n=len(a['ty']),target=h(a['server'].tobytes()),labels=checks['ty'],prediction=h(a['tpred'].tobytes()))
   z=metrics(p)
   assert z.iloc[-1]['round']==360
   rows.append(dict(**key,leader=lr['leader'][head],rate=step,lr_index=setting['choice'],permit=m1['permit'],
    **early(z),**validated,readout=readout,roster=m1['roster'],heldout=p.relative_to(CR).as_posix(),sha=m1['sha'],zero_groups=zeros,small_groups=small,small_max=peak))
   if not audit:
    checkpoints.append(z[['round','accuracy','f1','ce','valid_acc','train_acc','total_B']].assign(**key))
 if not audit:
  assert len(rows)==120 and len(warmup)==6 and len(list(where.rglob('*.npz')))==126
 print(q,t,len(warmup),len(rows),'audit ok')
 return rows,warmup,checkpoints
def agg(d,prior):
 a=[];fx=[];switch=[];fields=['acc','f1','ce']
 assert set(d['method'])==set(external+family)
 ids=['model','task','head','method']
 expected=d.merge(prior,on=ids,suffixes=['','1'])
 assert len(expected)==4320 and (expected.rate==expected.rate1).all() and (expected.leader==expected.leader1).all()
 assert (expected.wire_B==expected.wire_B1).all()
 for q,t in itertools.product(des['models'],des['tasks']):
  z=d[(d.model==q)&(d.task==t)]
  assert z.groupby(['seed','head']).acc0_count.nunique().max()==1
  assert z.groupby(['seed']).roster.nunique().max()==1 and z.roster.nunique()==6
  assert not set(z.seed)&set(prior.seed)
  for hd,dd in z.groupby('head'):
   sel=dd.leader.unique();assert len(sel)==1
   r=sel[0]
   xx={f:dd.pivot(index='seed',columns='method',values=f).sort_index()for f in fields}
   for m in family:
    for f in fields:
     sgn=-1 if f=='ce'else 1
     y=xx[f]*sgn
     res=bootmax(y[[m]+external].to_numpy())
     for k in ('avg','best'):res[k]*=sgn
     rel=(y[m]-y[r]).to_numpy()
     key=dict(model=q,task=t,head=hd,method=m)
     a.append(dict(**key,metric=f,**res,validation_method=r,peer=xx[f][r].mean(),**rowCI(rel,'validation_gap'),**multiple(rel)))
     for j,n in enumerate(n2):fx.append(dict(**key,seed=n,metric=f,leader=r,peer=xx[f].at[n,r],value=xx[f].at[n,m],delta=rel[j]))
   for test,base,tag in [('fedtwincast','right','delivery'),('low','fedtwincast','uplink'),('shaped','low','server')]:
    for n in n2:switch.append(dict(model=q,task=t,seed=n,head=hd,axis=tag,first=test,second=base,change=xx['acc'].at[n,test]-xx['acc'].at[n,base]))
 e=save(pd.DataFrame(a),'repeat_comparisons')
 save(pd.DataFrame(switch),'repeat_transitions')
 save(dsummary(pd.DataFrame(switch).groupby(['head','seed','axis'],as_index=False).change.mean(),['head','axis'],['change'],expected_seeds=n2),'repeat_steps')
 save(dsummary(d,['model','task','head','method','leader','rate'],fields,expected_seeds=n2),'repeat_methods')
 c=save(pd.DataFrame(fx),'repeat_deltas')
 gap=c[(c.metric=='acc')&(c.method=='shaped')].pivot(index=['model','task','seed'],columns='head',values='delta').reset_index()
 assert len(gap)==36 and not gap.isna().any().any()
 gap['interaction']=gap.multi-gap.single
 save(gap,'repeat_primary_cells')
 g=save(gap.groupby('seed',as_index=False)[['single','multi','interaction']].mean(),'repeat_primary_seeds')
 assert len(g)==6
 v=g.interaction.to_numpy()
 u=multiple(v)
 # Direct reference on the 64 equally likely strict sign patterns under the null.
 assert np.abs(v).min()>1e-9 or np.any(v==0)
 a0=v[v!=0]
 runs=[abs(sum(bits))for bits in itertools.product([-1,1],repeat=len(a0))]
 assert np.mean(np.greater_equal(runs,abs(np.sign(a0).sum())))==u['sign_p']
 report=save(pd.DataFrame([dict(n=6,**rowCI(v,'interaction'),**rowCI(g.single,'single'),**rowCI(g.multi,'multi'),**u)]),'repeat_primary')
 p=d.pivot(index=['model','task','method','seed'],columns='head',values='acc').reset_index();p['change']=p.multi-p.single
 save(dsummary(p,['model','task','method'],['single','multi','change'],expected_seeds=n2),'repeat_effects')
 print(report.round(6).to_string(index=False))
 print(e.query('metric=="acc"').groupby(['method','head'])[['gap','validation_gap']].mean().round(4))
def main(opt):
 full=not opt.audit
 rows=[];warmup=[];checkpoints=[]
 for q,t in itertools.product(opt.models,des['tasks']):
  a,b,c=panel(q,t,opt.audit)
  rows+=a;warmup+=b;checkpoints+=c
 if not full or set(opt.models)!=set(des['models']):return
 assert len(rows)==720 and len(warmup)==36 and len(checkpoints)==720
 prev=pd.read_csv(RT/'wider_seeds.csv')
 d=pd.DataFrame(rows)
 assert d.sha.nunique()==720 and not set(d.roster)&set(prev.roster if 'roster'in prev else ())
 assert len(prev)==720 and len(set(prev.seed))==6
 for (q,t),a in d.groupby(['model','task']):
  r=prev[(prev.model==q)&(prev.task==t)]
  assert len(r)==len(a)==120
  with np.load(CR/r.heldout.iloc[0],allow_pickle=False)as orig:
   assert set(a.labels)=={h(orig['ty'].astype('i4').tobytes())}
  entry=pd.read_csv(RT/f'wider_entries_{q}_{t}.csv')
  assert not set(a.roster)&set(entry.roster)
 assert d.groupby(['model','task','head','method']).rate.nunique().max()==1
 assert not d.duplicated(['model','task','seed','head','method']).any()
 save(pd.DataFrame(warmup),'repeat_sources')
 save(d,'repeat_seeds')
 save(pd.concat(checkpoints,ignore_index=True),'repeat_checkpoints')
 agg(d,prev)
if __name__=='__main__':
 ap=argparse.ArgumentParser()
 ap.add_argument('--audit',action='store_true')
 ap.add_argument('--models',nargs='+',choices=des['models'],default=des['models'])
 main(ap.parse_args())
