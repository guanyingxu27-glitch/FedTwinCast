"""Audit nested grid treatment and report sensitivity of readout contrasts.
Plots of the validation-selected peer are kept apart from the ex post best test mean.
"""
from review_measures import *
def get(n):return pd.read_csv(RT/(n+'.csv'))
def validate():
 u=get('equal_validation');v=get('wider_validation')
 keys=['model','task','head','seed','method','index']
 assert len(v)==5040 and len(u)==2160
 m=v[v['index']<3].merge(u,on=keys,validate='one_to_one',suffixes=['','0'])
 for k in ['count','digest','validation']:assert len(m)==len(u) and (m[k]==m[k+'0']).all(),k
 vals=[];scores=[];dist=[];ranks=[]
 for stage,k in [('equal',3),('wider',7)]:
  x=get(stage+'_seeds')
  p=get(stage+'_effects');r=get(stage+'_contrasts')
  select=x.drop_duplicates(['model','head','method','task']).copy()
  assert len(x)==720 and len(p)==60 and len(select)==120
  select['outer']=select.lr_index.isin([k-2,k-1])
  select['grid']=k
  ranks.append(select.groupby(['grid','head','method'],as_index=False).agg(selected=('rate','size'),boundary=('outer','sum')))
  # sum of test mistakes, per-run validation winner and all means kept intact
  for h,part in r.groupby('head'):
   for method,z in part.groupby('method'):
    assert len(z)==6
    w=dict(grid=k,head=h,method=method,boundaries=select[(select['head']==h)&(select.method==method)].outer.sum())
    for key in ['validation_gap','gap','f1_gap']:
     a=z[key].to_numpy()
     w[key]=a.mean();w[key+'_min']=a.min();w[key+'_max']=a.max()
     w[key+'_wins']=int((a>1e-10).sum());w[key+'_neg']=int((a< -1e-10).sum())
     w[key+'_above']=int((z[key+'_lo']>1e-10).sum())
     w[key+'_below']=int((z[key+'_hi']< -1e-10).sum())
    w['delta_under_best']=w['gap']-w['validation_gap'];assert w['delta_under_best']<=1e-8
    scores.append(w)
   for model,task in itertools.product(['q15','q30'],['massive','clinc','banking']):
    y=x[(x.model==model)&(x['head']==h)&(x.task==task)]
    g=y.groupby('method')
    val=y.leader.unique();assert len(val)==1 and g.size().min()==6
    wt={m:float(g.validation_pct.mean().loc[m])for m in external}
    assert wt[val[0]]==max(wt.values())
    for met,direction in [('acc',1),('ce',-1),('f1',1)]:
     by=y.pivot(index='seed',columns='method',values=met).sort_index()*direction
     for method in family:
      a=by[method]
      gap=bootmax(by[[method]+external].to_numpy())
      rel=a-by[val[0]]
      if met=='acc':
       t=part[(part.model==model)&(part.task==task)&(part.method==method)].iloc[0]
       assert abs(t.gap-gap['gap'])<1e-9 and t.validation_method==val[0]
      vals.append(dict(grid=k,model=model,task=task,head=h,metric=met,method=method,direction=direction,
         chosen=val[0],point=a.mean()*direction,peer=by[val[0]].mean()*direction,
         **rowCI(rel.values,'lead'),best_name=gap['ref'],best=gap['best']*direction,posthoc=gap['gap'],posthoc_lo=gap['gap_lo'],posthoc_hi=gap['gap_hi']))
  for m,t in p.groupby('method'):
   dist.append(dict(grid=k,method=m,minimum=t.change.min(),maximum=t.change.max(),mean=t.change.mean(),positive=(t.change>0).sum()))
 a=save(pd.concat(ranks,ignore_index=True),'grid_boundary')
 b=save(pd.DataFrame(scores),'grid_summary')
 save(pd.DataFrame(vals),'grid_endpoints');save(pd.DataFrame(dist),'grid_changes')
 print(a.groupby(['grid','head']).boundary.sum().to_string())
 print(b[['grid','head','method','validation_gap','validation_gap_wins','gap','gap_wins','gap_above','gap_below']].round(3).to_string(index=False))
def reuse():
 # Equal settings in either search must point to the same held-out predictions.
 ks=['model','task','method','head','seed','rate']
 a=get('equal_seeds').merge(get('wider_seeds'),on=ks,suffixes=('','0'),validate='one_to_one')
 for z in ['acc','ce','f1','wire_B','sha']:assert (a[z]==a[z+'0']).all()
 print('identical selected files in both grids:',len(a))
if __name__=='__main__':
 import itertools
 validate();reuse()
