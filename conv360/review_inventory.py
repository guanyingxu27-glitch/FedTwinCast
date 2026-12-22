"""Reconcile the post-review grid with its fixed protocol and source manifests. No fitted scores.
A physically distinct run is identified by size/task/head/seed/algorithm/rate.
Selected and fixed comparisons reuse the same run when those rates coincide.
"""
from pathlib import Path
import argparse,itertools,io,hashlib,json
import numpy as np,pandas as pd
Z=Path(__file__).resolve().parent
CR=Z/'results'; E=CR/'analysis'; B=E/'review'; RT=Z/'tables/review'; RF=Z/'tables/readout'
def h(b):return hashlib.sha256(b).hexdigest()
def fingerprint(p):return h(p.read_bytes())
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(df,label):
 RT.mkdir(parents=True,exist_ok=True)
 d=RT/(label+'.csv');temp=d.with_suffix('.part')
 df.to_csv(temp,index=False,encoding='utf-8-sig',lineterminator='\n',float_format='%.15g')
 temp.replace(d)
 return df
PP=Z/'scripts/review_plan.json'
plan=load(PP)
assert fingerprint(PP).startswith('d2e640bf8220')
M=plan['methods'];external=M[:6];family=M[6:]
GROUP=['model','task','seed'];primary=GROUP+['head','method','rate']
def selection(q,t):return E/'shared_range'/q/t/'selection.json'
def locked(q,t,m):
 if m=='shaped':return .004 if (q,t)==('q30','banking') else .012
 if m=='low':m='fedtwincast'
 a=load(selection(q,t))
 return a['rates'][m][a['choice'][m]]
def cells():
 for q,t,m in itertools.product(plan['size'],plan['tasks'],M):
  choice=locked(q,t,m);fix=plan['fixed'][m]
  for sd,head in itertools.product(plan['seeds'],plan['heads']):
   trial={.002,.004,.008} if (q,t)==('q30','massive') and m in ['fedtwincast','right'] else set()
   for lr in sorted({choice,fix}|trial):
    key=dict(model=q,task=t,seed=sd,head=head,method=m,rate=lr)
    mode='serial' if lr==choice and head=='multi' else 'cross'
    path=B/mode/q/t/head/(f'{sd}_{m}_{int(round(lr*1000000))}.npz')
    yield dict(**key,mode=mode,fixed=int(lr==fix),selected=int(lr==choice),stress=int(lr in trial),relative=path.relative_to(B).as_posix())
def verifyacc(z):
 y=z['ty'].astype(int);v=z['tpred'].astype(int)
 a=z['test'];assert np.isfinite(a).all() and a.shape==(66,3) and v.shape==(66,len(y))
 assert np.allclose((y==v).mean(1),a[:,0],atol=1e-12,rtol=0)
 k=max(y.max(),v.max())+1
 cnt=np.bincount(y,minlength=k);yes=cnt>0
 ids=k*np.arange(len(v))[:,None]
 pred=np.bincount((ids+v).ravel(),minlength=k*len(v)).reshape(len(v),k)
 tp=np.bincount((ids+v)[y==v],minlength=k*len(v)).reshape(len(v),k)
 f1=(2*tp[:,yes]/(pred+cnt)[:,yes]).mean(1)
 assert np.allclose(f1,a[:,1],atol=1e-12,rtol=0)
 assert abs(np.mean(z['tce'],dtype=np.float64)-a[-1,2])<1e-12
def origref(row):
 name=row.method;t=row.task;q=row.model;sd=row.seed
 if name in ['low','shaped']:files=[E/'lowlift'/q/t/'held'/f'{sd}.npz']if name=='low'else[E/'packetshape'/q/t/'shaped/held'/f'{sd}.npz']
 else:files=[j for nm in ('shared_range','paired')for j in(E/nm/q/t/'held').glob(f'{name}_{sd}_*.npz')]
 return next(f for f in files if fingerprint(f)==row.sha)
def checked(path,rec,reference=None):
 meta=load(path.with_suffix('.json'))
 assert fingerprint(path)==meta['sha'] and meta['rounds']==360
 assert meta['plan']==fingerprint(PP) and meta['selection']==fingerprint(selection(rec['model'],rec['task']))
 for k in ['method','seed','mode','head','rate','task']:assert meta[k]==rec[k]
 assert meta['size']==rec['model']
 oldhash=''
 with np.load(path,allow_pickle=False)as z:
  verifyacc(z)
  assert np.isfinite(z['valid']).all() and np.isfinite(z['train']).all()
  assert np.array_equal(z['cost'][:,4:8].sum(1),z['cost'][:,8]) and (np.diff(z['cost'][:,8])>0).all()
  assert np.all(np.diff(z['ticks'])>0)and z['ticks'][0]==0 and z['ticks'][-1]==360
  assert np.allclose(z['us'].sum(),meta['training']) and np.allclose(z['es'][-1],meta['seconds'])
  assert meta['roster']==str(z['roster']) and len(z['server'])==360 and len(z['rates'])==360
  if rec['method'] in family[1:]:
   assert len(z['wire'])==360 and z['cost'][-1,6]==360*8432
  if reference is not None:
   old=origref(reference);oldhash=reference.sha
   with np.load(old,allow_pickle=False)as orig:
    diff=[]
    for name in ['roster','readout','tpred','ty','cost','ticks','server','rates','train','test','valid','vpred','vy','wire','uplink','active','batches','owner','sensitivity','tce','effects']:
     if name in orig and(name not in z or not np.array_equal(orig[name],z[name])):diff.append(name)
    assert not diff,(rec['relative'],diff)
  zero=z['zero_groups'] if 'zero_groups'in z else np.empty((0,2))
  entry=[v for k,v in meta['codes'].items() if k in ('review_cross.py','review_zero.py','review_subnormal.py')]
  assert len(entry)==1 and entry[0] in {fingerprint(Z/'scripts'/x) for x in ['review_cross.py','review_cross_264.py','review_zero.py','review_subnormal.py']}
  tiny=z['small_groups'] if 'small_groups' in z else np.empty((0,4))
  assert tiny.shape[1]==4 and np.all(np.isfinite(tiny)) and (tiny[:,3]<2**-25).all()
  if len(tiny):assert rec['mode']=='cross' and rec['head']=='single' and rec['method']in ('low','shaped')
  m=dict(sha=meta['sha'],min_scale_cases=int(tiny[:,2].sum()),max_small=float(tiny[:,3].max(initial=0)),code=entry[0],roster=meta['roster'],original=oldhash,
         seconds=meta['seconds'],fit_seconds=meta['training'],peak_b=meta['peak'],rss_kib=meta['peak_rss_kib'],
         setup_seconds=float(z['setup']),start=float(z['begin_epoch']),end=float(z['begin_epoch'])+float(z['es'][-1]),
         ty_hash=h(z['ty'].tobytes()),readout=str(z['readout']),zero_count=int(zero[:,1].sum()),zero_rounds=int(len(zero)),zero_traced=int('zero_groups'in z))
 return m
def audit(strict=False,output=True):
 df=pd.DataFrame(list(cells()))
 assert not df.duplicated(primary).any() and len(df.query('mode=="serial"'))==360
 existing=set(p.relative_to(B).as_posix() for mode in ['cross','serial']for p in (B/mode).rglob('*.npz')if p.with_suffix('.json').exists())
 assert existing<=set(df.relative),existing-set(df.relative)
 old=pd.read_csv(RF/'results_journal_seeds.csv')
 refs={(r.model,r.task,r.seed,r.method):r for r in old.itertuples()}
 detail=[];absent=[]
 for rec in df.to_dict('records'):
  f=rec['relative']
  if f not in existing:absent.append(rec);continue
  oldref=refs[tuple(rec[k]for k in GROUP+['method'])]if rec['mode']=='serial'else None
  detail.append(dict(**rec,**checked(B/f,rec,oldref)))
 result=pd.DataFrame(detail)
 grid=df.assign(completed=df.relative.isin(existing).astype(int))
 summary=grid.groupby(['mode','model','task']).agg(expected=('completed','size'),done=('completed','sum'))
 print(summary.to_string(),flush=True)
 print('total / plan',len(result),len(df),'serial matches',result.original.str.len().gt(0).sum(),flush=True)
 assert (result.groupby(GROUP).roster.nunique()==1).all()
 assert (result.groupby(['task','model']).ty_hash.nunique()==1).all()
 for key,d in result.groupby(GROUP+['head']):assert d.readout.nunique()==1,(key,d.readout.unique())
 serial=result[result['mode']=='serial'].sort_values('start')
 gaps=serial.start.to_numpy()[1:]-serial.end.to_numpy()[:-1]
 if len(gaps):assert gaps.min()>-.01,('overlap',gaps.min())
 assert len(result)==len(existing)
 if output:
  save(grid,'run_grid');save(result,'audited_runs')
 if strict:assert not absent,len(absent)
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--strict',action='store_true')
 audit(p.parse_args().strict)
