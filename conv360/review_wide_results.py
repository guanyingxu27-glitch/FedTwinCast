"""Seven-rate equal-opportunity sensitivity. Compute both the fixed validation leader gap
and the gap to the best external test mean. Bootstrap is conditional on all development locks.
"""
from review_wide_seal import *
from review_measures import multiple,dsummary,bootmax,rowCI,metrics,early
def verify(q,t):
 fn=lockname(q,t);pick=load(fn)
 assert pick['protocol']==fingerprint(eqplan) and pick['source']==fingerprint(eqcode)
 manifest=pd.read_csv(RT/f'wider_entries_{q}_{t}.csv')
 assert len(manifest)==840 and h(json.dumps(dict(zip(manifest.validation,manifest.digest)),sort_keys=True).encode())==pick['inputs']
 assert set(manifest.seed)==set(plan['seeds'])
 stores=[];checks={}
 for head,m,sd in itertools.product(plan['heads'],M,plan['seeds']):
  opt=pick['rates'][head][m];j=opt['choice'];lr=opt['lr']
  assert j==np.argmax(opt['hits']) and lr==rates(m)[j]
  z=manifest[(manifest.method==m)&(manifest['head']==head)]
  assert z.groupby('index')['count'].sum().tolist()==opt['hits']
  validation=location(q,t,head,sd,m,j)
  assert fingerprint(validation)==z[(z['index']==j)&(z.seed==sd)].digest.item()
  f=location(q,t,head,sd,m,j,True)
  meta=load(f.with_suffix('.json'))
  assert fingerprint(f)==meta['sha'] and meta['size']==q and meta['task']==t and meta['seed']==sd
  assert f.is_relative_to(B/'wideh')==opt['extra']
  if f.is_relative_to(B/'gridh'):
   assert meta['secondary']==fingerprint(prefix.eqplan) and meta['codes'][prefix.eqcode.name]==fingerprint(prefix.eqcode)
   assert meta['permit']==fingerprint(prefix.lockname(q,t)) and meta['rate']==lr and meta['method']==m and meta['head']==head
  if opt['extra']:
   assert meta['secondary']==fingerprint(eqplan) and meta['codes'][eqcode.name]==fingerprint(eqcode)
   assert meta['permit']==fingerprint(fn) and meta['method']==m and meta['head']==head and meta['rate']==lr
  with np.load(f,allow_pickle=False)as a,np.load(validation,allow_pickle=False)as b:
   verifyacc(a)
   assert len(a['ticks'])==66 and a['ticks'][-1]==360 and a['rates'][0]==lr
   for k in ['vy','roster','server','rates','readout','wire','effects','uplink']:
    if k in b:assert np.array_equal(a[k],b[k]),(f,validation,k)
   assert np.array_equal(a['vpred'][-5:],b['vpred'][-5:]),(f,validation)
   assert str(a['roster'])==checks.setdefault(('roster',sd),str(a['roster']))
   assert checks.setdefault('labels',h(a['ty'].astype('i4').tobytes()))==h(a['ty'].astype('i4').tobytes())
  w=metrics(f)
  stores.append(dict(model=q,task=t,head=head,method=m,seed=sd,rate=lr,lr_index=j,heldout=f.relative_to(CR).as_posix(),sha=meta['sha'],
         leader=pick['leader'][head],validation_pct=100*max(opt['hits'])/opt['n'],additional=opt['extra'],**early(w)))
 return pd.DataFrame(stores)
def contrast(d):
 a=[];steps=[];dt=[]
 for (q,t),p in d.groupby(['model','task']):
  u=dict(model=q,task=t)
  for head,x in p.groupby('head'):
   best=x.leader.unique();assert len(best)==1;v=best[0]
   acc=x.pivot(index='seed',columns='method',values='acc').sort_index()
   f1=x.pivot(index='seed',columns='method',values='f1').sort_index()
   for m in family:
    z=acc[[m]+external].to_numpy();delta=acc[m].to_numpy()-acc[v].to_numpy()
    a.append(dict(**u,head=head,method=m,**bootmax(z),validation_method=v,accuracy_baseline=acc[v].mean(),
         **rowCI(delta,'validation_gap'),**rowCI(f1[m].to_numpy()-f1[v].to_numpy(),'f1_gap'),**multiple(delta)))
   for x0,y0,tag in [('fedtwincast','right','delivery'),('low','fedtwincast','uplink'),('shaped','low','server')]:
    for sd in plan['seeds']:
     steps.append(dict(**u,head=head,axis=tag,seed=sd,candidate=x0,reference=y0,change=acc[x0].loc[sd]-acc[y0].loc[sd]))
  v=p.pivot(index=['method','seed'],columns='head',values='acc').reset_index()
  v['change']=v.multi-v.single
  dt.append(v.assign(**u))
 save(pd.DataFrame(steps),'wider_transitions')
 steps=pd.DataFrame(steps).groupby(['head','seed','axis'],as_index=False).change.mean()
 save(dsummary(steps,['head','axis'],['change']),'wider_steps')
 dd=save(pd.concat(dt,ignore_index=True),'wider_readout')
 save(dsummary(dd,['model','task','method'],['single','multi','change']),'wider_effects')
 z=save(pd.DataFrame(a),'wider_contrasts')
 print(z[z.method=='shaped'][['model','task','head','validation_method','validation_gap','ref','gap','gap_lo','gap_hi']].round(3).to_string(index=False))
def main():
 files=sorted(RT.glob('wider_entries_q*_*.csv'));assert len(files)==6
 c=save(pd.concat([pd.read_csv(f) for f in files],ignore_index=True),'wider_validation')
 assert len(c)==5040 and not c.duplicated(primary).any()
 d=save(pd.concat([verify(q,t)for q,t in itertools.product(plan['size'],plan['tasks'])],ignore_index=True),'wider_seeds')
 assert len(d)==720 and not d.duplicated(primary).any()
 print('additional',d.additional.sum(),sum(c.validation.str.contains('/widev/')))
 d0=dsummary(d,['model','task','head','method'],['acc','ce','f1','drop60','wire_B'])
 pk=['model','task','head','method']
 sel=d[pk+['leader','rate','validation_pct']].drop_duplicates();assert len(sel)==120
 save(d0.merge(sel,on=pk,validate='one_to_one'),'wider_cells')
 contrast(d)
if __name__=='__main__':main()
