"""Normalize against the original decoder on the exact same link, release and state.
Two ledgers: fixed deployments and iterated model updates, never mixed or extrapolated.
"""
from review_tails import *
from review_comm import pooled,p95
def service():
 frames=read('service_all')
 aq=frames.query("family=='cell30' and cap==128 and n==24 and tau==12").copy()
 assert len(aq)==6 and aq.paid.eq(0).all()
 assert aq.no_pre_ok.eq(1).all() and aq.feasible.eq(1).all()
 aq['link']=aq.panel*3+1
 b=aq.set_index('link')
 trial=read('shared_outcomes').query("panel=='balanced' and method=='fedtwincast'")[['link','bytes']].drop_duplicates()
 assert len(trial)==6
 models=read('shared_totals')
 identical=read('shared_outcomes').query("method in ['mean','full','singleton','fedtwincast']")
 assert identical.groupby('link').bytes.nunique().eq(1).all()
 entries=[]
 for r in trial.itertuples():
  a=b.loc[r.link]
  assert abs(a.cum_system/24-r.bytes)<1e-6
  plain=a.plain;history=a['tail'];paid=a.paid
  down=8432*24;bitmap=41*24*24;fixed=40*24
  raws=plain*24
  reports=a.cum_payload-history-paid-plain*(24-a.tau)
  assert a.cum_feedback==bitmap+fixed+a.cum_payload
  assert down+a.cum_feedback==a.cum_system and a.cum_payload>=0 and reports>0
  assert a.cum_payload==reports+paid+history+plain*(24-a.tau)
  row=dict(link=int(r.link),down=down,receivers=bitmap,fixed=fixed,group=reports,prepayment=paid,
           remainder=history,new_bitmaps=plain*(24-a.tau),payload=a.cum_payload,feedback=a.cum_feedback,
           full=a.cum_system,per_release=a.cum_system/24,peak_system=8432+41*24+40+a.peak,
           ack_wire=a.ack_wire,full_sync=bitmap+fixed+raws+down,
           extra_pct=100*a.cum_feedback/down,save_vs_full=raws-a.cum_payload,
           payload_saved_pct=100*(raws-a.cum_payload)/raws,
           feedback_saved_pct=100*(raws-a.cum_payload)/(raws+bitmap+fixed),
           total_saved_pct=100*(raws-a.cum_payload)/(raws+bitmap+fixed+down))
  entries.append(row)
 book=pd.DataFrame(entries).sort_values('link')
 print('cell',book.mean(numeric_only=True).round(5).to_dict())
 save(book,'cell_ledger')
 budgets=book.drop(columns='link').agg(['mean','min','max']).T.rename_axis('measure').reset_index()
 save(budgets,'cell_ledger_summary')
 # The apparent advantage over raw round-wise bitmaps is not a benefit of prepayment in these six releases.
 out=frames.query("n==24 and cap==128").copy()
 out['sum_feedback_B']=out.cum_feedback
 out['save_B']=out.raw_wire*24-out.cum_feedback
 out['added_vs_naive']=out['tail']+out.paid-out.full_width
 out['overrun_without']=np.maximum(0,out.no_pre-out.cap)
 out['extra_confirm_if_split']=((out.no_pre+out.cap-1)//out.cap-1).clip(lower=0)
 assert out.added_vs_naive.eq(0).all() and out.extra_confirm_if_split.eq(out.naive_extra).all()
 save(out,'ack_compare')
 save(pooled(out,['family'],lambda y:dict(n_req=len(y),prepaid=(y.paid>0).sum(),no_split=y.no_pre_ok.sum(),
      with_split=y.feasible.sum(),mean_external=y.cum_system.mean(),mean_feedback=y.cum_feedback.mean(),
      gain_B=y.save_B.mean(),min_gain_B=y.save_B.min(),max_gain_B=y.save_B.max(),paid_mean=y.paid.mean(),
      paid_max=y.paid.max(),peak_unpaid=y.no_pre.max(),peak_pre=y.ack_payload.max(),
      peak_total_feedback_B=41*24+40+y.peak.max(),min_extra_sum=y.extra_confirm_if_split.sum(),
      min_extra_max=y.extra_confirm_if_split.max(),min_extra_mean=y.extra_confirm_if_split.mean(),
      p95_overrun=p95(y.overrun_without),max_overrun=y.overrun_without.max())), 'ack_economics')
 h=read('shared_devices').query("panel=='balanced'")
 assert h.ref_error.min()>0
 h['relative']=100*(h.ref_error-h.error)/h.ref_error
 assert np.allclose(h.relative,h.rel_reduction)
 h['obs']=1
 h['lower']=h.error<h.ref_error;h['higher']=h.error>h.ref_error
 sub=h.groupby(['model','method']).agg(mean_pct=('relative','mean'),median_pct=('relative','median'),
       min_pct=('relative','min'),max_pct=('relative','max'),param_count=('lower','sum'),harm_count=('higher','sum')).reset_index()
 mix=models.query("task=='all' and model!='all'").merge(sub,on=['model','method'],validate='many_to_one')
 assert (mix.param_count==mix.param_down).all()and (mix.harm_count==mix.param_up).all()
 save(mix,'joint_endpoints')
def counts():
 w=[]
 for it in (pairs15('main_panels_v1.tar.gz',['main']),pairs30(['main'])):
  for size,p,z,sha in it:
   task,part,sd,ix=fields(p)
   base=z['outcome'][:,:,:,0].transpose(1,0,2)
   dx=z['outcome'][:,:,:,1].transpose(1,0,2)
   assert dx.shape==base.shape==(5,11,24) and base.min()>0
   assert np.all(base==base[0])and np.all(dx[0]==0)and np.all(dx[4]<=0)
   rel=-100*dx/base;gain=np.maximum(rel,0);risk=np.maximum(-rel,0)
   for j,m in enumerate(RULES):
    win=dx[j]<0;lose=dx[j]>0
    w.append(dict(model=size,task=task,seed=sd,link=ix,method=m,n=win.size,helped=win.sum(),hurt=lose.sum(),
       both=(win&(dx[4]<0)).sum(),common_amount=np.minimum(gain[j],gain[4]).sum(),
       common_cases=gain[j][dx[4]<0].sum(),decrease=gain[j].sum(),increase=risk[j].sum(),net=rel[j].sum(),
       peak_harm=risk[j].max(),peak_gain=gain[j].max()))
 d=pd.DataFrame(w)
 quantities=['n','helped','hurt','both','decrease','increase','net','common_amount','common_cases']
 def group(keys):
  g=d.groupby(keys+['method'])
  avg=g[quantities].sum().join(g[['peak_harm','peak_gain']].max()).reset_index()
  for k in ['net','decrease','increase']:avg['average_'+k]=avg[k]/avg.n
  avg['common_mass_pct']=100*avg.common_amount/avg.decrease.replace(0,np.nan)
  avg['common_count_pct']=100*avg.both/avg.helped.replace(0,np.nan)
  avg['common_presence_pct']=100*avg.common_cases/avg.decrease.replace(0,np.nan)
  return avg
 u=group([])
 check=read('opportunity_total').set_index('method').loc[u.method]
 assert np.array_equal(check[['n','helped','hurt','both']].values,u[['n','helped','hurt','both']].values)
 print(u[['method','average_net','average_decrease','average_increase','peak_harm','common_count_pct','common_mass_pct']].round(6).to_string(index=False))
 save(u,'opportunity_fraction');save(d,'opportunity_components');save(group(['model','task']),'opportunity_strata')
if __name__=='__main__':service();counts()
