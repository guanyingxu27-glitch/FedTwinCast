"""Paired model-delivery, accuracy, communication and timing audit.
No model selection or interpolation. All selected rates come from sealed development manifests.
A checkpoint used for a budget diagnostic is the LAST observation inside that budget.
This diagnostic is distinct from the newly trained, budget-adjusted comparison in Fig.12(d).
"""
from review_inventory import *
from review_tails import pct_ci,weights
from math import comb
from functools import lru_cache
J=pd.read_csv(RF/'results_journal_seeds.csv')
def intervals(x,multiplicity=1):
 x=np.asarray(x,float)
 assert len(x)==6 and np.isfinite(x).all()
 a,w=weights(len(x));b=a@x;o=b.argsort();cdf=np.cumsum(w[o])
 p=.025/multiplicity
 return b[o[np.searchsorted(cdf,np.array([p,1-p])*cdf[-1])]]
def rowCI(x,prefix='acc',adj=1):
 mu=float(np.mean(x));l,u=intervals(x,adj)
 return {prefix:mu,prefix+'_lo':l,prefix+'_hi':u}
def dsummary(x,labels,stats,*,expected_seeds=None):
 check=plan['seeds'] if expected_seeds is None else expected_seeds
 assert len(check)==len(set(check))==6
 rows=[]
 for key,v in x.groupby(labels,sort=False):
  d=dict(zip(labels,key))
  assert sorted(v.seed)==check
  for name in stats:d.update(rowCI(v.sort_values('seed')[name],name))
  rows.append(d)
 return pd.DataFrame(rows)
def yes(s):return int(s>0)
def multiple(x):
 # Exact two-sided sign test (ties omitted), with n explicit.
 a=int(np.sum(x>0));b=int(np.sum(x<0));n=a+b
 return dict(ahead=a,behind=b,tied=len(x)-n,sign_p=min(1,2*sum(comb(n,k)for k in range(min(a,b)+1))/2**n))
def metrics(source):
 with np.load(source,allow_pickle=False)as z:
  ticks=z['ticks'].astype(int)
  cost=z['cost']
  assert np.array_equal(cost[:,8],cost[:,4:8].sum(1))and cost.shape==(360,9)
  init=cost[0,4]
  arr=np.vstack(([init,0,0,0,init],cost[ticks[1:]-1,4:9]))
  assert np.all(np.diff(arr[:,4])>0)
  out=pd.DataFrame(arr,columns=['init_B','up_B','down_B','feedback_B','total_B'])
  out['round']=ticks;out['accuracy']=z['test'][:,0]*100;out['f1']=z['test'][:,1]*100;out['ce']=z['test'][:,2]
  out['valid_acc']=z['valid'][:,0]*100;out['train_acc']=z['train'][:,0]*100
  out['rate0']=z['rates'][0]
  if 'us' in z:
   out['fit_s']=np.r_[0,z['us'].cumsum()][ticks];out['elapsed_s']=z['es']
   out['setup_s']=float(z['setup'])
  if 'effects'in z:
   e=z['effects']
   assert e.shape==(360,6) and not np.any(e[:,1:3])
   out['applied_groups']=np.r_[0,e[:,0].cumsum()][ticks]
   out['received_improved']=np.r_[0,e[:,5].cumsum()][ticks]
  return out
def ledger():
 # Common rate contrasts use a separate panel. These numbers describe the locked tuned settings.
 raw=[]
 for r in J.itertuples():
  part=metrics(origref(r))
  for key in ('model','task','method','seed'):part[key]=getattr(r,key)
  last=part.iloc[-1]
  assert abs(last.accuracy-r.acc)<1e-8 and int(last.total_B)==r.total
  raw.append(part)
 x=pd.concat(raw,ignore_index=True);assert len(x)==360*66
 out=save(x,'locked_curves')
 end=x[x['round']==360].copy()
 # Unrounded mean and seed-wise margins, including uncertainty. Do not infer equivalence from a point gap.
 st=[]
 for key,b in end.groupby(['model','task']):
  d={m:t.sort_values('seed').reset_index(drop=True)for m,t in b.groupby('method')}
  for arm in family[1:]:
   for ref in ['right']+(['fedtwincast']if arm!='fedtwincast'else []):
    a=d[arm];z=d[ref];diff=a.accuracy-z.accuracy
    for j in range(6):
     row={**dict(zip(['model','task'],key)),**dict(method=arm,reference=ref,seed=int(a.seed[j]),
      acc=diff[j],f1=a.f1[j]-z.f1[j],ce=a.ce[j]-z.ce[j])}
     for u in ('total_B','up_B','down_B','feedback_B','init_B'):
      row[u]=a[u][j];row['ref_'+u]=z[u][j]
      row['reduction_'+u]=100*(1-a[u][j]/z[u][j]) if z[u][j]>0 else np.nan
     st.append(row)
 paired=save(pd.DataFrame(st),'delivery_pairs')
 rows=[]
 for key,xm in paired.groupby(['model','task','method','reference']):
  row=dict(zip(['model','task','method','reference'],key))
  for field in ['acc','f1','ce']:row.update(rowCI(xm[field],field))
  row.update(rowCI(xm.acc,'adj_acc',6));row.update(multiple(xm.acc))
  row.update({z:xm[z].mean() for z in xm if z.endswith('_B')})
  rows.append(row)
 v=save(pd.DataFrame(rows),'delivery_totals')
 a=v.query('method=="fedtwincast" and reference=="right"')
 print('FTC vs Full B',a[['model','task','acc','acc_lo','acc_hi','reduction_total_B','reduction_down_B']].round(5).to_string(index=False))
 return x
def early(d):
 # Minimum across measured updates in the first sixty rounds; recovery to the round-zero value.
 early=d[(d['round']>0)&(d['round']<=60)];first=d.iloc[0];late=d.iloc[-1]
 point=early.loc[early.accuracy.idxmin()]
 t=int(point['round'])
 q=d[(d['round']>t)&(d.accuracy>=first.accuracy)]
 return dict(acc0=first.accuracy,acc_min60=point.accuracy,trough_t=t,ce0=first.ce,ce_at_min60=point.ce,
  peak_ce60=early.ce.max(),drop60=max(first.accuracy-point.accuracy,0),below0=int(point.accuracy<first.accuracy),
  recover_t=(q['round'].min() if not q.empty else np.nan)if point.accuracy<first.accuracy else 0,
  valid0=first.valid_acc,valid_at_min60=point.valid_acc,train0=first.train_acc,train_at_min60=point.train_acc,
  acc=late.accuracy,f1=late.f1,ce=late.ce,wire_B=late.total_B)
def startloss(df,fields,prefix):
 rows=[]
 for key,d in df.groupby(fields,sort=False):
  rows.append({**dict(zip(fields,key)),**early(d.reset_index(drop=True))})
 m=save(pd.DataFrame(rows),prefix+'_seeds')
 v=dsummary(m,[i for i in fields if i!='seed'],['acc0','acc_min60','peak_ce60','drop60','below0','acc','f1','ce','wire_B'])
 save(v,prefix+'_summary')
 return v
def targets(df,label):
 rows=[]
 for key,g in df.groupby(GROUP):
  task=key[1];end=g[(g.method=='right')&(g['round']==360)].accuracy.iloc[0]
  goals=dict(rel90=end*.9,rel95=end*.95,absolute={'massive':80,'clinc':95,'banking':90}[task])
  for name,a in g.groupby('method'):
   a=a.sort_values('round')
   for tag,y in goals.items():
    s=a[a.accuracy>=y];cut=int(len(s)>0);z=s.iloc[0] if cut else a.iloc[-1]
    row={**dict(zip(GROUP,key)),**dict(method=name,target=tag,threshold=y,reached=cut,last_round=a['round'].max(),
          t=z['round']if cut else np.nan,at_B=z.total_B if cut else np.nan,at_level=z.accuracy if cut else np.nan,
          censored_cost_B=0 if cut else z.total_B,initial_B=a.init_B.iloc[0],limit_B=a.total_B.iloc[-1])}
    for k in ('fit_s','elapsed_s'):
     if k in a:row['first_'+k]=z[k]if cut else np.nan
    rows.append(row)
 a=save(pd.DataFrame(rows),label+'_target_runs')
 m=a.groupby(['model','task','method','target']).agg(n=('seed','size'),reached=('reached','sum'),t_reached=('t','median'),
       pooled_target=('threshold','mean'),median_if_reached_B=('at_B','median'),min_B=('at_B','min'),max_B=('at_B','max'),
       max_limit_B=('limit_B','max')).reset_index()
 m['missed']=m.n-m.reached;m['all_reached_B']=m.median_if_reached_B.where(m.missed==0)
 save(m,label+'_targets')

def dose(panel,fields):
 # 360 selected runs, all checkpoints at their actual measured budgets.
 for link in fields:
  edges=['model','task','seed']
  compare=[]
  for key,g in panel.groupby(edges,sort=False):
   for ref in ('shaped','fedtwincast','right'):
    cap=g[g.method==ref][link].max()
    for m,d in g.groupby('method'):
     ok=d[(d[link]<=cap)]
     r=ok.iloc[-1] if len(ok)else None
     row=dict(**dict(zip(edges,key)),method=m,cap_method=ref,cap=cap,status=('unaffordable'if r is None else 'complete'if r['round']==360 else 'checkpoint'))
     for c in ['round','accuracy','ce','f1',link,'total_B']:row[c]=np.nan if r is None else r[c]
     compare.append(row)
  z=save(pd.DataFrame(compare),'last_at_'+link)
  v=z.groupby(['model','task','method','cap_method'],sort=False).agg(n=('seed','size'),observed=('round','count'),cap=('cap','mean'),final_round=('round','mean'),acc=('accuracy','mean'),f1=('f1','mean'),ce=('ce','mean')).reset_index()
  v.loc[v.observed!=6,['acc','f1','ce']]=np.nan
  save(v,'summary_at_'+link)
def bootmax(v):
 # Re-select highest external mean INSIDE each paired seed draw.
 a,w=weights(6);point=v.mean(0)
 z=a@v
 th=z[:,0]-z[:,1:].max(axis=1)
 order=th.argsort();cdf=np.cumsum(w[order]);l,u=th[order[np.searchsorted(cdf,np.array([.025,.975])*cdf[-1])]]
 ref=external[int(np.argmax(point[1:]))]
 return dict(ref=ref,avg=point[0],best=point[1:].max(),gap=point[0]-point[1:].max(),gap_lo=l,gap_hi=u)
def factorial(inv,strict=True):
 d=[];tim=[];earlyrows=[]
 # Until the serial studies finish, the exact original multiview locks stand in for the same results (no times).
 assert len(inv[inv['mode']=='cross'])==1044
 missing=[]
 if len(inv.query('mode=="serial"'))<360:
  assert not strict
  names=set(inv.relative)
  missing=[rec for rec in cells()if rec['mode']=='serial' and rec['relative']not in names]
 df=pd.concat((inv,pd.DataFrame(missing)),ignore_index=True)
 orig={(r.model,r.task,r.method,r.seed):r for r in J.itertuples()}
 for r in df.itertuples():
  actual=pd.notna(r.sha)
  src=B/r.relative if actual else origref(orig[(r.model,r.task,r.method,r.seed)])
  w=metrics(src)
  key={k:getattr(r,k)for k in primary}
  assert abs(float(w.rate0.iloc[0])-r.rate)<1e-10
  d.append(dict(**key,selected=r.selected,fixed=r.fixed,stress=r.stress,**early(w)))
  if r.stress==1:earlyrows.append(w.assign(**key))
  if actual and r.mode=='serial':
   w=w.assign(**key,peak_B=r.peak_b,host_KiB=r.rss_kib)
   tim.append(w)
 d=save(pd.DataFrame(d),'head_seeds')
 assert len(d)==1404
 save(pd.concat(earlyrows,ignore_index=True),'stress_trajectories')
 stress=startloss(pd.concat(earlyrows,ignore_index=True),primary,'early_rate')
 counts=[];effects=[];contra=[];margin=[];drift=[]
 for arm in ('fixed','selected'):
  t=d[d[arm]==1].copy();assert len(t)==720
  for key,g in t.groupby(['model','task']):
   block=dict(regime=arm,model=key[0],task=key[1])
   acc_a=g.pivot(index='seed',columns=['head','method'],values='acc')
   for head in ['single','multi']:
    tab=acc_a[head]
    for ref in family:
     v=tab[[ref]+external].to_numpy()
     margin.append(dict(**block,head=head,method=ref,**bootmax(v)))
   for name in M:
    g0=g[g.method==name].sort_values('seed')
    a=g0[g0['head']=='single'].set_index('seed')
    b=g0[g0['head']=='multi'].set_index('seed')
    assert np.array_equal(a.rate,b.rate) and len(a)==len(b)==6
    for sd in a.index:
     row=dict(**block,method=name,seed=sd,rate=float(a.rate.loc[sd]))
     for k in ['acc','f1','ce','wire_B','drop60']:
      row['single_'+k]=a.loc[sd,k];row['multi_'+k]=b.loc[sd,k];row[k]=b.loc[sd,k]-a.loc[sd,k]
     effects.append(row)
   for x,y,tag in [('fedtwincast','right','delivery'),('low','fedtwincast','uplink'),('shaped','low','server')]:
    add=acc_a['single'][x]-acc_a['single'][y];new=acc_a['multi'][x]-acc_a['multi'][y]
    for sd in add.index:
     contra.append(dict(**block,axis=tag,candidate=x,reference=y,seed=sd,single=add[sd],multi=new[sd],interaction=new[sd]-add[sd]))
   for k in ['single','multi']:
    h=g[g['head']==k]
    for sd in plan['seeds']:
     q=h[h.seed==sd].set_index('method')
     for left,right in [('right','fedtwincast'),('fedtwincast','low'),('low','shaped')]:
      for metric in ('acc','f1','ce','drop60','wire_B','acc0'):
       drift.append(dict(**block,head=k,seed=sd,original=left,candidate=right,metric=metric,
                      reference=q.loc[left,metric],value=q.loc[right,metric],change=q.loc[right,metric]-q.loc[left,metric]))
 summary=dsummary(pd.DataFrame(effects),['regime','model','task','method'],['single_acc','multi_acc','acc','f1','ce','wire_B','drop60'])
 save(summary,'head_effects')
 save(pd.DataFrame(effects),'head_differences')
 save(pd.DataFrame(margin),'head_margins')
 save(pd.DataFrame(drift),'head_steps')
 save(pd.DataFrame(contra),'head_contrasts')
 q=dsummary(pd.DataFrame(contra),['regime','model','task','axis'],['single','multi','interaction'])
 save(q,'head_interactions')
 pool=pd.DataFrame(contra).groupby(['regime','axis','seed'],as_index=False)[['single','multi','interaction']].mean()
 overall=save(dsummary(pool,['regime','axis'],['single','multi','interaction']),'head_overall')
 print(overall[overall.regime=='fixed'].round(4).to_string(index=False))
 if strict:
  assert len(tim)==360
  t=save(pd.concat(tim,ignore_index=True),'elapsed_curves')
  summary=dsummary(t[t['round']==360],['model','task','method'],['elapsed_s','fit_s','setup_s','peak_B','host_KiB','accuracy','f1','total_B'])
  save(summary,'elapsed_summary')
  targets(t,'elapsed')
  dose(t,['fit_s','elapsed_s'])
if __name__=='__main__':
 import sys
 g=ledger()
 startloss(g,GROUP+['method'],'locked_early')
 targets(g,'locked')
 dose(g,['total_B'])
 if 'cross' in sys.argv or 'full' in sys.argv:
  d=pd.read_csv(RT/'audited_runs.csv')
  factorial(d,'full'in sys.argv)
