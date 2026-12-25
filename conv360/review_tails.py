from review_clients import *
import itertools,functools
from math import factorial
SETTINGS=['panel','model','task','deadline','version']
INDICES=SETTINGS+['seed','link']
RATES={'less':'task_degradation','less05':'task_degradation_05','less1':'task_degradation_1','more':'task_gain',
       'param_up':'parameter_degradation','param_down':'parameter_gain','f1_down':'macro_degradation'}
MEANS=['bytes','accuracy','task_f1','client_acc','min_acc','tail_acc','tail3_acc','base_tail_acc','fixed_tail_delta',
       'mean_client_f1','full_label_f1','tail_client_f1','delta','client_delta','f1_delta','sample_harm','worst_drop',
       'delta_tail','delta_min','delta_tail3','task_tail_drop','param_base','param_mean','param_delta']
COUNTS=list(RATES)+['clients_fixed','clients_broken','n','n_test','reduce_correct','reduce_wrong','hurt_correct','hurt_wrong','same_wrong','paired_up_joint','paired_down_joint']
def read(f):return pd.read_csv(A/(f+'.csv'))
@functools.lru_cache(None)
def weights(n):
 assert n==6
 a=np.array([np.bincount(p,minlength=n)for p in itertools.combinations_with_replacement(range(n),n)])
 count=np.array([factorial(n)//np.prod([factorial(x)for x in v])for v in a],dtype=int)
 assert count.sum()==n**n
 return a/n,count
def pct_ci(v):
 v=np.asarray(v);a,w=weights(len(v))
 b=a@v;o=b.argsort();cdf=np.cumsum(w[o])
 return b[o[np.searchsorted(cdf,np.array([.025,.975])*cdf[-1])]]
def summarize(frame,group):
 q=frame.groupby(group,sort=False)
 rates=q[COUNTS].sum().join(q[MEANS].mean())
 rates['peak_drop']=q.worst_drop.max()
 rates['minimum_over_runs']=q.min_acc.min()
 rates['mean_drop_conditioned']=rates.sample_harm*rates.n/rates.less.replace(0,np.nan)
 rates['decline_given_error_reduction_pct']=100*rates.reduce_wrong/rates.param_down.replace(0,np.nan)
 rates['improve_given_error_reduction_pct']=100*rates.reduce_correct/rates.param_down.replace(0,np.nan)
 for num,stat in RATES.items():rates[stat]=rates[num]*100/rates.n
 return rates.reset_index()
def roll(df,by):
 allcols=set(SETTINGS)-set(by)
 w=summarize(df,by+['method'])
 for k in allcols:w[k]='all' if k!='deadline'else -1
 return w
def expand(df):
 pool=[]
 for drop in ([],['task'],['model','task']):
  k=[i for i in SETTINGS if i not in drop]
  pool.append(roll(df,k))
  if drop:pool.append(roll(df.query("panel=='cell'"),[i for i in k if i!='deadline']))
 z=pd.concat(pool,ignore_index=True)
 assert not z.duplicated(SETTINGS+['method']).any()
 return z
def compare(df,focus='fedtwincast'):
 keep=['accuracy','mean_client_f1','client_acc','min_acc','tail_acc','base_tail_acc','sample_harm',
       'task_degradation','task_degradation_05','task_degradation_1','parameter_degradation','macro_degradation']
 result=[]
 for key,x in df.groupby(['panel','version','model','deadline'],sort=False):
  for task in ['all']+sorted(x.task.unique()):
   y=x if task=='all'else x[x.task.eq(task)]
   yy=summarize(y,['method','seed'])
   ref=yy[yy.method.eq(focus)].sort_values('seed')
   for method,u in yy.groupby('method',sort=False):
    if method==focus:continue
    u=u.sort_values('seed')
    assert np.array_equal(u.seed,ref.seed)
    for name in keep:
     v=ref[name].values-u[name].values
     lo,hi=pct_ci(v)
     result.append(dict(panel=key[0],version=key[1],model=key[2],deadline=key[3],task=task,
        method=method,outcome=name,Nseed=len(v),focus=ref[name].mean(),other=u[name].mean(),diff=v.mean(),
        low=lo,high=hi,positive=(v>0).sum(),negative=(v<0).sum(),zero=(v==0).sum()))
 return pd.DataFrame(result)
def main():
 d=read('paired_outcomes')
 for m in ['tail_acc','min_acc','tail3_acc']:
  orig=d[d.method.eq('baseline')].set_index(INDICES)[m]
  d['delta_'+m.replace('_acc','')]=d[m]-d.set_index(INDICES).index.map(orig).astype(float)
 d['task_tail_drop']*=100
 assert np.isfinite(d['delta_min']).all() and not d.duplicated(INDICES+['method']).any()
 allinfo=expand(d);byseed=summarize(d,SETTINGS+['seed','method'])
 dif=compare(d)
 check=allinfo.query("panel=='cell' and model=='q15' and deadline==30 and version==24")
 detail=allinfo[allinfo.task.ne('all')].set_index(SETTINGS+['method']).sort_index()
 grouped=byseed.groupby(SETTINGS+['method'])
 assert detail.index.equals(grouped.size().index)
 assert grouped.size().eq(6).all()
 np.testing.assert_allclose(detail.accuracy,grouped.accuracy.mean(),rtol=1e-12,atol=1e-10)
 assert detail.accuracy.between(0,100).all()
 pd.testing.assert_frame_equal(detail[COUNTS],grouped[COUNTS].sum(),check_dtype=False,check_exact=True)
 assert (allinfo.reduce_correct+allinfo.reduce_wrong).le(allinfo.param_down).all()
 assert (allinfo.hurt_correct+allinfo.hurt_wrong).le(allinfo.param_up).all()
 assert (allinfo.reduce_wrong+allinfo.hurt_wrong+allinfo.same_wrong).eq(allinfo.less).all()
 assert (allinfo.param_down+allinfo.param_up).le(allinfo.n).all()
 assert (allinfo.less+allinfo.more).le(allinfo.n).all()
 coarse=['panel','deadline','version','method']
 sums=d.groupby(coarse)[COUNTS].sum()
 rolled=allinfo[allinfo.task.eq('all')&allinfo.model.eq('all')].set_index(coarse)
 pd.testing.assert_frame_equal(rolled.loc[sums.index,COUNTS],sums,check_dtype=False,check_exact=True)
 print(check[check.task.eq('all')][['method','client_acc','tail_acc','min_acc','mean_client_f1','task_degradation','peak_drop']].round(4).to_string(index=False))
 save(allinfo,'tail_summary');save(byseed,'tail_seed');save(dif,'tail_paired')
 if __debug__:
  print(dif.query("panel=='cell' and model=='q15' and task=='all' and deadline==30 and version==24 and outcome=='task_degradation'")[['method','diff','low','high']].round(4).to_string(index=False))
if __name__=='__main__':main()
