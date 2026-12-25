from review_window_results import get_new, links, save, D, Q,T,seeds,names
import pandas as pd,numpy as np,itertools
def compare():
 panel,_=links()
 rows=[]
 assert names[4:]==['fedtwincast','local_projection']
 for model,task,seed in itertools.product(Q,T,seeds):
  _,a=get_new(D/f'window_{model}_{task}_{seed}.npz')
  assert list(a['method'])==names
  assert np.array_equal(a['link'],panel['link'])and np.array_equal(a['ms'],panel['ms'])
  y=a['y'];o=a['who'];nn=np.bincount(o,minlength=24)
  x=a['detail']
  for i in range(30):
   ms=int(a['ms'][i]);link=int(a['link'][i])
   hits=np.stack([np.bincount(o[pred==y],minlength=24) for pred in a['pred'][i]])
   assert (hits==x[i,:,:,2]).all()and (x[i,:,:,3]==nn).all()
   for device in range(24):
    e,ff,pp=x[i,[0,4,5],device,0]
    packets=int(panel['mask'][i,device,23].sum())
    d=hits[:,device]-hits[0,device]
    assert 0<=pp<=e and 0<=ff<=e and np.isfinite(e)
    assert packets or (pp==e and ff==e)
    assert packets or not d.any()
    s='both' if (pp<e and ff<e)else 'neither' if pp==e and ff==e else 'local' if pp<e else 'ftc'
    rows.append((model,task,seed,link,ms,device,packets,s,int(nn[device]),int(hits[0,device]),d[4],d[5],int(a['changed'][i,4,device]),int(a['changed'][i,5,device])))
 z=pd.DataFrame(rows,columns='model task seed link deadline device received scope n correct delta_ftc delta_local changed_ftc changed_local'.split())
 assert len(z)==len(Q)*len(T)*len(seeds)*len(panel['ms'])*24 and not z.duplicated(list(z)[:6]).any()
 assert z.scope.isin(['both','local','ftc','neither']).all()
 assert z.received.between(0,10).all() and z.correct.between(0,z.n).all()
 for method in ['ftc','local']:
  delta=z['delta_'+method];changed=z['changed_'+method]
  assert changed.isin([0,1]).all() and (z.correct+delta).between(0,z.n).all()
  assert (delta.eq(0)|changed.eq(1)).all()
  assert (~z.scope.isin([method,'both'])|changed.eq(1)).all()
 z=z.assign(dn_ftc=z.delta_ftc.lt(0).astype(int),dn_local=z.delta_local.lt(0).astype(int),
            up_ftc=z.delta_ftc.gt(0).astype(int),up_local=z.delta_local.gt(0).astype(int))
 fields='dn_ftc dn_local up_ftc up_local delta_ftc delta_local changed_ftc changed_local'.split()
 def by(group):
  g=z.groupby(group);r=g[fields].sum();r['cases']=g.size();r['diff']=r.dn_ftc-r.dn_local
  return r.reset_index()
 summary=by(['model','deadline','scope'])
 key=['model','deadline']
 totals=summary.groupby(key)[fields+['cases','diff']].sum()
 direct=by(key).set_index(key).sort_index()
 pd.testing.assert_frame_equal(totals,direct[totals.columns],check_dtype=False,check_exact=True)
 assert totals.cases.sum()==len(z)
 assert (summary.dn_ftc+summary.up_ftc).le(summary.changed_ftc).all()
 assert (summary.dn_local+summary.up_local).le(summary.changed_local).all()
 v=summary[summary.scope=='both']
 print(by(['scope']).to_string(index=False))
 print(v[['model','deadline','cases','dn_ftc','dn_local','diff']].to_string(index=False))
 save(z,'window_intersection');save(summary,'window_mix')
if __name__=='__main__':compare()
