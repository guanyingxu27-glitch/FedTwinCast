if not __debug__:raise SystemExit('Run with assertions enabled')
import sys,json,itertools
from pathlib import Path
import numpy as np,pandas as pd
base=Path(__file__).resolve().parents[1]
interim='--interim' in sys.argv
out=base/('work/diagnostics' if interim else 'tables')
df=pd.read_csv(out/'trace_windows.csv.gz')
ident=['model','task','seed','panel','hardware','window']
methods=['Original','Single','FedTwinCast','Local projection']
focus=methods[2]
assert not df.duplicated(ident+['method']).any()
assert (df.groupby(ident).size()==4).all()
assert ((df['requests']>0)&(df['exposure']==24*df['versions'])).all()
def save(name,x):x.to_csv(out/(name+'.csv'),index=False,float_format='%.14g')
vol=df.columns[df.columns.get_loc('exposure'):].tolist()
only_max=['max_drop','max_direct_loss']
iagg={k:('max'if k in only_max else 'sum')for k in vol}
additive=['fixed','added','net','avoided_nll','dec','drop','gain','inc','direct_gain','direct_loss','to_down','from_down','same_state','err_weight','corrected','introduced','harm','positive','both','changed','better','worse','requests','exposure','hits','ce','client_acc','client_macro','avoided_pp','dec1','down_despite_param_gain']
def derive(x):
 se=x.exposure.where(x.exposure>0);q=x.requests.where(x.requests>0)

 x=x.assign(accuracy=100*x.hits/q,nll=x.ce/q,client_accuracy=x.client_acc/se,client_f1=x.client_macro/se,
   losses_pct=100*x.dec/se,gross_errors_pm=1e6*x['drop']/q,mean_weighted_error=x.err_weight/se,
   paired_pp=100*x.net/q,paired_pm=1e6*x.net/q,paired_nll=x.avoided_nll/q,
   better_pct=100*x.better/se,worse_pct=100*x.worse/se)
 if 'versions' in x.columns:
  x=x.assign(worst_pct=x.worst/x.versions,tail_pct=x.bottom10/x.versions,base_tail_pct=x.orig_bottom10/x.versions,
             macro_f1=x.macro/x.versions,fee_per_round=x.fee/x.versions,fee_per_run=x.fee/x.runs)
 if 'method' in x:x.loc[x.method.eq('Original'),'same_state']=np.nan
 return x

for title,more in [('total',[]),('case',['model','task']),('byseed',['seed']),('station',['hardware']),('link',['panel','hardware'])]:
 key=['window',*more,'method']
 x=derive(df.groupby(key,as_index=False).agg(iagg))
 save('long_'+title,x)
 if title=='total':
  print(x[x.window.eq('full')][['method','accuracy','paired_pm','paired_nll','dec','drop','gain','losses_pct','tail_pct','client_f1','fee_per_run']].round(8).to_string(index=False))
st=pd.read_csv(out/'stratum_totals.csv',dtype={'level':str})
sg=st.groupby(['kind','level','method'],as_index=False)[additive].sum()
save('condition_pooled',derive(sg));save('condition_bycase',derive(st))
for tag in ['loss','current','prior','packets']:
 t=sg[sg.kind.eq(tag)].groupby('method')[additive].sum()
 w=df[df.window.eq('full')].groupby('method')[additive].sum()
 assert np.allclose(t,w,rtol=1e-9,atol=2e-8),tag
m=pd.read_csv(out/'by_version.csv.gz')
sums=m.groupby(['method','t'],as_index=False)[additive].sum()
acc=sums[['method','t']].copy()
acc[additive]=sums.groupby('method')[additive].cumsum()
save('time_cumulative',derive(acc));save('time_point',derive(sums))

d=derive(df).set_index(ident+['method']).sort_index()
us=d.xs(focus,level='method')
def compare(z):
 assert us.index.equals(z.index)
 x=pd.DataFrame(dict(acc_pp=us.accuracy-z.accuracy,avoided_pm=z.paired_pm,
   nll=z.nll-us.nll,macro_pp=us.macro_f1-z.macro_f1,client_pp=us.client_accuracy-z.client_accuracy,
   clientF1_pp=us.client_f1-z.client_f1,tail_pp=us.tail_pct-z.tail_pct,tail0_pp=us.base_tail_pct-z.base_tail_pct,
   worst_pp=us.worst_pct-z.worst_pct,drop_pp=z.losses_pct-us.losses_pct,drop1_pp=100*(z.dec1-us.dec1)/z.exposure,
   gross_pm=z.gross_errors_pm-us.gross_errors_pm,improve_pp=100*(z.inc-us.inc)/z.exposure,positive_pp=100*(us.positive-z.positive)/z.exposure,
   harm_pp=100*(z.harm-us.harm)/z.exposure,extra_B=us.fee_per_run-z.fee_per_run,weight_reduction=z.mean_weighted_error-us.mean_weighted_error))
 assert np.allclose(x.acc_pp*1e4,x.avoided_pm,rtol=1e-7,atol=1e-6)
 return x
rng=np.random.default_rng(190360)

all_ix=np.asarray(list(itertools.product(range(6),repeat=6)))
wt=np.eye(6)[all_ix].mean(1)
ws=rng.multinomial(6,np.ones(6)/6,size=10000)/6
wp=rng.multinomial(15,np.ones(15)/15,size=10000)/15
cross=(ws[:,:,None]*wp[:,None,:]).reshape(10000,90)
intervals=[];direct=[]
for label in [methods[0],methods[1],methods[3]]:
 z=d.xs(label,level='method');u=compare(z).reset_index()
 u['vs']=label
 direct.append(u)
 if interim:continue
 cols=list(compare(z).columns)
 for period in ['full','before','active','terminal','p1','p2','p3','p4','p5','p6']:
  v=u[u.window.eq(period)]
  groups=[(('all','all'),v)]+list(v.groupby(['model','task']))
  for (model,task),x in groups:
   M=x.groupby(['seed','panel'])[cols].mean().sort_index()
   assert len(M)==90 and np.isfinite(M.values).all()
   target=M.values.mean(0);rows=M.values.reshape(6,15,-1)

   rseed=rows.mean(1);boot=wt@rseed;dboot=cross@M.values
   a,b=np.percentile(boot,[2.5,97.5],axis=0)
   c,e=np.percentile(dboot,[2.5,97.5],axis=0)
   for j,k in enumerate(cols):
    intervals.append(dict(window=period,model=model,task=task,vs=label,outcome=k,estimate=target[j],lo=a[j],hi=b[j],joint_lo=c[j],joint_hi=e[j],
       seed_min=rseed[:,j].min(),seed_max=rseed[:,j].max(),positive_seeds=int((rseed[:,j]>1e-12).sum()),negative_seeds=int((rseed[:,j]<-1e-12).sum())))
pd.concat(direct).to_csv(out/'paired_runs.csv.gz',index=False,compression={'method':'gzip','mtime':0},float_format='%.14g')
if not interim:
 f=pd.DataFrame(intervals)
 save('effects',f)
 print(f[f.model.eq('all') & f.window.eq('full') & f.outcome.isin(['acc_pp','nll','drop_pp'])].iloc[:,:10].round(7).to_string(index=False))
 b=pd.read_csv(out/'traffic_360.csv').sort_values('panel')
 a=us.reset_index().query('window=="full"').groupby('panel').fee.mean()
 assert np.all(a.values==b.cumulative.values)
 p=pd.read_csv(out/'single_harm.csv',dtype={'pct':float})
 assert len(p)==df.loc[(df.method=='Single')&(df.window=='active'),'harm'].sum()
 assert (p.pct>0).all() and np.isfinite(p.pct).all()
 print('Single-positive paired',p[['queries','changed','fixed','added','single_orig','ftc_orig','ftc_single']].sum().to_dict())
