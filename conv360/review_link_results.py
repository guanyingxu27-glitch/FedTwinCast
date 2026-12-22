"""Leave-one-profile-out diagnostic using the same balanced held-out partition.
Cases conditioned on both errors decreasing are descriptive, not randomized arms.
"""
from review_support import *
def cells():
 v=read('shared_devices').query("panel=='balanced'").set_index(ix).sort_index()
 a=v[v.method==F];b=v[v.method=='local_projection']
 assert len(a)==len(b)==5184 and a.index.equals(b.index)
 assert np.array_equal(a.original,b.original) and np.array_equal(a['size'],b['size'])
 c=pd.DataFrame(dict(ftc_lower=a.reward,local_lower=b.reward,n=a['size'],original=a.ref_error,ftc=a.error,local=b.error,
   ftc_acc=a.acc,local_acc=b.acc,original_acc=100*a.original/a['size'],fewer_ftc=a.decline.astype(int),fewer_ref=b.decline.astype(int),
   more_ftc=(a.correct>a.original).astype(int),more_ref=(b.correct>b.original).astype(int),cases=1)).reset_index().rename(columns={'receiver':'client'})
 return c.assign(channel='cell')
def station(g):
 y=pd.read_csv(R/'evidence/analysis/main_per_panel.csv')
 y=y[y.rule=='fedtwincast'].sort_values(['task','seed','link'])
 p=read('gnb_events')
 p=p[p.model=='q15'].sort_values(['task','seed','link'])
 assert len(y)==len(p)==270
 np.testing.assert_allclose(p.ftc_total.to_numpy(),-264*y.delta.to_numpy(),rtol=1e-9,atol=1e-9)
 pairs=y[['link','hardware']].drop_duplicates().reset_index(drop=True)
 assert len(pairs)==15 and pairs.hardware.nunique()==4
 assert np.array_equal(y.link.to_numpy(),pairs.loc[p.link,'link'].to_numpy())
 g=g.assign(station=g.link.map(pairs.hardware),drop_gap=100*(g.fewer_ftc-g.fewer_ref),acc_gap=g.ftc_acc-g.local_acc)
 assert not g.station.isna().any()
 assert not g.loc[g.received.eq(0),['ftc_lower','local_lower','fewer_ftc','fewer_ref','more_ftc','more_ref']].to_numpy().any()
 outputs=[];seeds=[]
 for q,df in g.groupby('model'):
  for s,x in [('all',df),('both',df[df.ftc_lower&df.local_lower])]:
   for omitted in [None]+sorted(x.station.unique()):
    u=x[x.station!=omitted] if omitted else x
    counts=u.groupby(['seed','station']).size()
    assert (counts>0).all() and len(counts)==6*(4-bool(omitted))
    v=u.groupby(['seed','station'])[['drop_gap','original_acc','acc_gap','ftc','local','original','ftc_acc','local_acc']].mean().groupby('seed').mean()
    a,b=pct_ci(v.drop_gap)
    w=dict(model=q,scope=s,omitted=omitted or 'none')
    outputs.append(dict(**w,lo=a,hi=b,**v.mean().to_dict()))
    seeds.append(v.reset_index().assign(**w))
 summ=pd.DataFrame(outputs)
 save(pd.concat(seeds,ignore_index=True),'channel_station_seeds')
 save(summ,'channel_station')
 print(summ.groupby(['model','scope']).drop_gap.agg(['min','max']).round(3))
 w=g.groupby(['model','received'],as_index=False).agg(n=('link','size'),error_better_ftc=('ftc_lower','sum'),error_better_local=('local_lower','sum'),
  declines_ftc=('fewer_ftc','sum'),declines_local=('fewer_ref','sum'),increases_ftc=('more_ftc','sum'),increases_local=('more_ref','sum'),
  accuracy_diff=('acc_gap','mean'),drop_diff=('drop_gap','mean'))
 save(w,'channel_packet_count')
def main():
 g=read('gnb_devices').assign(channel='gnb');c=cells()
 station(g)
 all_cases=pd.concat([g[c.columns],c],ignore_index=True)
 pairs=[];stats=[];details=[];seeds=[]
 for (q,h),a in all_cases.groupby(['model','channel']):
  w=read('gnb_support')if h=='gnb'else read('support').query("panel=='balanced' and method=='local_projection'")
  assert len(a)==(6480 if h=='gnb'else 2592) and a.original.min()>0
  assert np.all(a.groupby('link').size()==432)
  for subset,x in [('all',a),('both',a[a.ftc_lower&a.local_lower])]:
   u=dict(model=q,channel=h,scope=subset)
   x=x.copy()
   for method in ['ftc','local']:
    x[method+'_rel']=100*(x.original-x[method])/x.original
   x['drop_delta']=100*(x.fewer_ftc-x.fewer_ref);x['score_delta']=x.ftc_acc-x.local_acc
   x['excess']=x.ftc_rel-x.local_rel
   b=x.groupby('seed')[['cases','fewer_ftc','fewer_ref','more_ftc','more_ref']].sum()
   l,r=confidence(b);seeds.append(b.reset_index().assign(**u))
   z=w[(w.model==q)&(w.overlap==subset)];assert len(z)==1
   t=z.iloc[0];assert t.cases==len(x)
   np.testing.assert_allclose([t.conditional_diff,t.ci_low,t.ci_high],[x.drop_delta.mean(),l,r],atol=1e-8)
   excl=[];exclt=[]
   for k in sorted(a.link.unique()):
    m=x.link==k
    assert m.any()
    v=x[m];excl.append(x[~m].drop_delta.mean())
    details.append(dict(**u,link=k,n=len(v),drop_delta=v.drop_delta.mean(),acc_gap=v.score_delta.mean(),
      param_delta=v.excess.mean(),omit_delta=excl[-1],local_worse=v.fewer_ref.sum(),ftc_worse=v.fewer_ftc.sum()))
   for k in sorted(a.task.unique()):
    m=x.task==k;v=x[m];exclt.append(x[~m].drop_delta.mean())
    stats.append(dict(**u,task=k,n=len(v),drop_delta=v.drop_delta.mean(),acc_gap=v.score_delta.mean(),
      param_delta=v.excess.mean(),omit_delta=exclt[-1],local_worse=v.fewer_ref.sum(),ftc_worse=v.fewer_ftc.sum()))
   pairs.append(dict(**u,n=len(x),ftc_down=x.fewer_ftc.sum(),local_down=x.fewer_ref.sum(),ftc_up=x.more_ftc.sum(),
      local_up=x.more_ref.sum(),ftc_param_pct=x.ftc_rel.mean(),local_param_pct=x.local_rel.mean(),ftc_rel_median=x.ftc_rel.median(),local_rel_median=x.local_rel.median(),
      delta=x.drop_delta.mean(),ci_low=l,ci_high=r,link_min=min(excl),link_max=max(excl),task_min=min(exclt),task_max=max(exclt),
      ftc_wins=(x.score_delta>0).sum(),local_wins=(x.score_delta<0).sum(),acc_gap=x.score_delta.mean()))
 d=pd.DataFrame(pairs);assert len(d)==8
 save(d,'channel_response');save(pd.concat(seeds,ignore_index=True),'channel_seeds');save(pd.DataFrame(details),'channel_links');save(pd.DataFrame(stats),'channel_tasks')
 print(d[['model','channel','scope','n','ftc_down','local_down','ftc_param_pct','local_param_pct','delta','ci_low','ci_high','link_min','link_max','task_min','task_max']].round(4).to_string(index=False))
if __name__=='__main__':main()
