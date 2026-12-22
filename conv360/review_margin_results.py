"""Compare task decision margins only after the original predictions were frozen.
The units are prediction instances, repeated within model seeds and links.
"""
from review_tails import *
from review_comm import SD,benchmeta
def grade(sz,task,sd):
 code=f'{sz}_{task}_{sd}';name='margins_'+code;data='task30_'+code
 fp=SD/(name+'.npz');raw=SD/(data+'.npz');info=benchmeta(name)
 assert digest(fp.read_bytes())==info['sha'] and digest(raw.read_bytes())==info['source']==benchmeta(data)['sha']
 for k,f in [('protocol','review_margin_plan.json'),('reuse','review_shared.py'),('entry','review_margin.py')]:
  assert digest((Z/'scripts'/f).read_bytes())==info[k]
 result=[]
 with np.load(raw,allow_pickle=False)as a,np.load(fp,allow_pickle=False) as z:
  y=a['y'];who=a['who'];D=z['D'];m=z['methods'].tolist();ref=z['reference']
  assert D.shape==(6,10,2,len(y))and info['tested']==len(y)*60
  assert np.isfinite(D).all() and np.all(D[:,0,:,:]==0) and np.isfinite(ref).all()
  for idx,p in enumerate(z['settings']):
   lab=a['p'+str(p)];loss=a['l'+str(p)]
   gap,ce,part=ref[idx];low=part.astype(bool)
   assert (gap>=0).all() and (ce>=0).all() and (part==low).all() and low.sum()==(len(y)+9)//10
   assert gap[low].max()<=gap[~low].min()
   orig=lab[0];before=orig==y
   for j,method in enumerate(m):
    width,dce=D[idx,j]
    assert (width>=0).all()
    stable=gap>width;change=orig!=lab[j]
    assert not (stable&change).any()
    after=lab[j]==y
    assert np.all(ce+dce>=-1e-10)
    improved=(loss[j]-loss[0])[who]<0
    if method=='fedtwincast':assert np.all(improved[change])
    for band,mask in [('low',low),('rest',~low),('all',np.ones(len(y),bool))]:
     counts=lambda event:np.count_nonzero(mask&event)
     pk=dict(model=sz,task=task,seed=sd,link=int(p),method=method,band=band)
     result.append(dict(**pk,samples=mask.sum(),base=counts(before),correct=counts(after),stable=counts(stable),
       changed=counts(change),fixed=counts(after&~before),broken=counts(before&~after),ties=counts(gap==0),
       approved_violations=counts(stable&change),improved_flips=counts(improved&change),improved_n=counts(improved),
       sum_width=width[mask].sum(),sum_gap=gap[mask].sum(),sum_ce=ce[mask].sum(),sum_dce=dce[mask].sum(),
       width_max=width[mask].max(),count_identical=counts(width==0)))
 return result
def summary(data,by):
 count=['samples','base','correct','stable','changed','fixed','broken','ties','approved_violations',
       'improved_flips','improved_n','sum_width','sum_gap','sum_ce','sum_dce','count_identical']
 g=data.groupby(by)
 whole=g[count].sum().join(g.width_max.max()).reset_index()
 assert (whole.fixed-whole.broken==whole.correct-whole.base).all()and not whole.approved_violations.any()
 for col,dest in [('stable','cert_pct'),('changed','flip_pct'),('fixed','fix_pct'),('broken','break_pct')]:
  whole[dest]=whole[col]*100/whole.samples
 for col in ('ce','dce','width','gap'):whole['mean_'+col]=whole['sum_'+col]/whole.samples
 whole['mean_dacc']=(whole.correct-whole.base)*100/whole.samples
 whole['within_band_switches_pct']=100*whole.changed/whole['changed'].where(whole.band.eq('all')).groupby([whole[k]for k in by if k!='band']).transform('max').replace(0,np.nan)
 return whole
def main():
 w=[]
 for k in itertools.product(['q15','q30'],['massive','clinc','banking'],range(62001,62007)):w+=grade(*k)
 x=pd.DataFrame(w)
 assert len(x)==6480
 q=x[x.band.eq('all')].sort_values(['model','task','seed','link','method'])
 chk=read('shared_outcomes').query("panel=='balanced'").sort_values(['model','task','seed','link','method'])
 assert np.array_equal(chk.clients_fixed,q.fixed)and np.array_equal(chk.clients_broken,q.broken) and np.array_equal(chk.n_test,q.samples)
 levels=['model','method','band']
 a=summary(x,levels);b=summary(x,levels+['task']);c=summary(x,levels+['task','seed'])
 for table,rows in [('events',x),('pooled',a),('tasks',b),('seeds',c)]:save(rows,'margin_'+table)
 print(a[a.method.eq('fedtwincast')][['model','band','samples','stable','ties','changed','fixed','broken','mean_dce','within_band_switches_pct']].to_string(index=False))
if __name__=='__main__':main()
