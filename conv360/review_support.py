"""On what receiver deliveries does each rule actually change the deployed right factor?
Post-treatment descriptive decomposition only; no new selection or causal reweighting.
"""
from review_tails import *
from review_comm import SD,benchmeta
F='fedtwincast'
ix=['model','task','seed','link','receiver']
def fingerprints():
 rows=[]
 for label in sorted(SD.glob('sharedtest_*_6200?.npz')):
  info=benchmeta(label.stem);assert digest(label.read_bytes())==info['sha']
  with np.load(label,allow_pickle=False)as c:
   factors=c['factors'];err=c['error'];ms=c['methods'].tolist();ps=c['profile']
  a=factors!=factors[:,0:1]
  assert np.array_equal(a,err!=err[:,0:1])
  b=factors==factors[:,4:5]
  for j,p in enumerate(ps):
   for l,r in enumerate(ms):
    for u in range(24):
     rows.append([info['model'],info['task'],info['seed'],p,u,r,a[j,l,u],b[j,l,u]])
 q=pd.DataFrame(rows,columns=ix+['method','changed','same_factor'])
 assert len(q)==51840 and not q.duplicated(ix+['method']).any()
 return q
def confidence(z):
 # Matched seed bootstrap with replacement; ratio of device totals for each resample.
 wt,count=weights(6)
 vals=wt@z[['fewer_ftc','fewer_ref','cases']].to_numpy()
 a=100*(vals[:,0]-vals[:,1])/vals[:,2]
 order=a.argsort();cs=count[order].cumsum()
 return a[order[np.searchsorted(cs,cs[-1]*np.array([.025,.975]))]]
def main():
 h=fingerprints()
 d=read('shared_devices').merge(h,how='inner',validate='many_to_one',on=ix+['method'])
 assert len(d)==155520 and not d.duplicated(ix+['panel','method']).any()
 z=d.set_index(ix+['panel']).sort_index();ref=z[z.method==F]
 assert np.all(ref.changed==ref.reward)and not (ref.error>ref.ref_error).any()
 assert not ((~z.changed)&((z.correct!=z.original)|z.decline)).any()
 cols=['cases','fewer_ftc','fewer_ref','more_ftc','more_ref','only_ftc_declined','only_ref_declined','both_declined',
       'different','ftc_error_down','ref_error_down','ftc_error_up','ref_error_up','ftc_gt_ref','ftc_lt_ref','mean_shift_sum_pp']
 tables=[]
 for m in ['mean','full','singleton','local_projection','tq_mse','svd_rs','mtdc_rs']:
  a=z[z.method==m]
  assert ref.index.equals(a.index)and np.array_equal(ref['size'],a['size'])and np.array_equal(ref.original,a.original)
  col=np.select([ref.changed&a.changed,ref.changed,a.changed],['both','ftc_only','other_only'],default='neither')
  u=ref.decline;v=a.decline
  tbl=pd.DataFrame(dict(method=m,overlap=col,cases=1,fewer_ftc=u,fewer_ref=v,more_ftc=ref.correct>ref.original,
     more_ref=a.correct>a.original,only_ftc_declined=u&~v,only_ref_declined=~u&v,both_declined=u&v,different=~a.same_factor,
     ftc_error_down=ref.reward,ref_error_down=a.reward,ftc_error_up=ref.error>ref.ref_error,ref_error_up=a.error>a.ref_error,
     ftc_gt_ref=ref.correct>a.correct,ftc_lt_ref=ref.correct<a.correct,mean_shift_sum_pp=100*(ref.correct-a.correct)/ref['size']))
  tables.append(tbl.reset_index().groupby(['model','task','seed','panel','method','overlap'])[cols].sum().reset_index())
 t=pd.concat(tables,ignore_index=True)
 save(t,'support_seed')
 keys=['panel','model','method']
 q=t.groupby(keys+['overlap'])[cols].sum().reset_index()
 tt=t.groupby(keys)[cols].sum().reset_index();tt['overlap']='all'
 tab=pd.concat([q,tt],ignore_index=True)
 tab['difference']=tab.fewer_ftc-tab.fewer_ref
 tab['ftc_pct']=tab.fewer_ftc*100/tab.cases;tab['ref_pct']=tab.fewer_ref*100/tab.cases
 tab['conditional_diff']=tab.difference*100/tab.cases
 tab['mean_shift_pp']=tab.mean_shift_sum_pp/tab.cases
 tab['unconditional_contribution']=tab.difference*100/2592
 assert np.all(tt.cases==2592)
 assert (tab.fewer_ftc==tab.only_ftc_declined+tab.both_declined).all()
 assert (tab.fewer_ref==tab.only_ref_declined+tab.both_declined).all()
 for key,g in t.groupby(keys):
  for label,v in [('all',g),('both',g[g.overlap=='both'])]:
   w=v.groupby('seed')[cols].sum()
   if len(w)==6 and min(w.cases)>0:
    k=(tab.panel==key[0])&(tab.model==key[1])&(tab.method==key[2])&(tab.overlap==label)
    l,u=confidence(w);tab.loc[k,'ci_low']=l;tab.loc[k,'ci_high']=u
 save(tab,'support')
 q=tab.query("panel=='common' and method in ['local_projection','singleton']")[keys+['overlap','cases','different','fewer_ftc','fewer_ref','conditional_diff','ci_low','ci_high']]
 print(q.round(3).to_string(index=False))
if __name__=='__main__':main()
