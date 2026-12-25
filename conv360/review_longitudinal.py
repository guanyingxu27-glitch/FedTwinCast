from review_tails import *
def stats(arm,f):
 with get(f)as t:
  assert t['method'].tolist()==RULES and not t['unresolved'].any()
  task,sz=str(t['task']),str(t['model']);sd=int(t['seed']);ix=int(t['panel'])
  y=t['ty'].astype(int)
  who=np.empty(len(y),int);who[np.random.default_rng(1789).permutation(len(y))]=np.arange(len(y))%24
  A=t['tpred'];k=t['ticks'].astype(int)
  assert np.array_equal(A[-1],t['last'][[0,4]]) and np.array_equal(A[k<14,0],A[k<14,1])
  assert (k[k>=14]==np.r_[15,18,21,24,np.arange(30,361,6)]).all()
  assert np.max(abs((A==y).mean(axis=2)-t['test'][:,:,0]))<1e-8
  box=t['loss'][:,4]-t['loss'][:,0]
  assert np.isfinite(box).all() and np.all(box<=0) and np.all(box[:13]==0)
  post=k>=14;ticks=k[post];v=A[post];D=t['test'][post,1]-t['test'][post,0]
  ph=box[ticks-1]
  previous=v[:,0]==y;now=v[:,1]==y
  counts=np.bincount(who,minlength=24)
  assert counts.min()>0 and counts.max()-counts.min()<=1 and len(ticks)==60
  h=len(ticks);coord=who[None,:]+24*np.arange(h)[:,None]
  def bins(boolean):return np.bincount(coord[boolean],minlength=h*24).reshape(h,24)
  hit=bins(now);ref=bins(previous)
  fixed=bins(now&~previous);broken=bins(~now&previous)
  assert np.array_equal(hit-ref,fixed-broken)
  delta=hit-ref;gain=delta>0;down=delta<0;drop=-delta*100/counts
  assert np.all(gain<=fixed) and np.all(down<=broken)
  assert np.all(fixed+broken<=counts)
  old=ref*100/counts;new=hit*100/counts
  def bottom(x):return (np.sort(x,axis=1)[:,:3]@[1.,1.,.4])/2.4
  def total(x):return x.sum(axis=1)
  def ever(x):return np.logical_or.accumulate(x,axis=0)
  def n_ever(x):return total(ever(x))
  raw=box[13:]
  pk=dict(arm=arm,model=sz,task=task,seed=sd,link=ix)
  ac=dict(version=ticks,n=np.repeat(24,h),param_good=total(ph<0),param_bad=total(ph>0),
    up=total(gain),down=total(down),down05=total(200*delta<-counts),down1=total(100*delta<-counts),
    fixed=total(fixed),broken=total(broken),worst_drop=np.maximum(0,drop.max(1)),worst_gain=np.maximum(0,-drop.min(1)),
    delta_tail=bottom(new)-bottom(old),delta_min=new.min(1)-old.min(1),
    delta_mean=-drop.mean(1),task_accuracy_difference=100*D[:,0],task_macro_difference=100*D[:,1],ce_difference=D[:,2],
    ever_down=n_ever(down),ever_up=n_ever(gain),ever_both=total(ever(gain)&ever(down)),
    ever_only_up=total(ever(gain)&~ever(down)),ever_only_down=total(ever(down)&~ever(gain)),
    ever_down1=n_ever(100*delta<-counts),ever_parameter_better=n_ever(ph<0),
    full_ever_parameter_better=n_ever(raw<0)[ticks-14])
  assert (ac['ever_only_down']+ac['ever_only_up']+ac['ever_both']<=24).all()
  final=dict(n=24,points=h,accuracy_better=total(gain).sum(),accuracy_worse=total(down).sum(),
     all_better=(raw<0).sum(),all_worse=(raw>0).sum(),total_parameter=raw.size,paired_gain=total(ph<0).sum(),
     params_ever=ac['full_ever_parameter_better'][-1],accuracy_ever_up=ac['ever_up'][-1],accuracy_ever_down=ac['ever_down'][-1],
     ever_only_up=ac['ever_only_up'][-1],ever_only_down=ac['ever_only_down'][-1],ever_both=ac['ever_both'][-1],
     ever_down1=ac['ever_down1'][-1],always_unchanged=24-sum(ac[j][-1]for j in ['ever_only_up','ever_only_down','ever_both']),
     tested=24*h,positive=total(fixed).sum(),negative=total(broken).sum(),samples=h*len(y),
     fingerprint=digest(f.read_bytes()))
  return pd.DataFrame({**ac,**pk}),{**pk,**final}
def pool(df,ix):
 cols=['n','param_good','param_bad','up','down','down05','down1','fixed','broken','ever_down','ever_up','ever_both',
        'ever_only_up','ever_only_down','ever_down1','ever_parameter_better','full_ever_parameter_better']
 med=['delta_tail','delta_min','delta_mean','task_accuracy_difference','task_macro_difference','ce_difference']
 q=df.groupby(ix,sort=True)
 x=q[cols].sum().join(q[med].mean()).join(q[['worst_drop','worst_gain']].max()).reset_index()
 for k in ['param_good','param_bad','up','down','ever_down','ever_up','ever_both','ever_only_up','ever_only_down','ever_down1','ever_parameter_better','full_ever_parameter_better']:
  x[k+'_pct']=100*x[k]/x.n
 return x
def main():
 tables=[];end=[]
 for arm,d in ARMS.items():
  q=Z/'results'/d
  ps=sorted(q.glob('*/*/transfer/s*_p??.npz' if arm=='original'else '*/*/s*_p??.npz'))
  assert len(ps)==540
  for f in ps:
   z,u=stats(arm,f);tables.append(z);end.append(u)
  print(arm,len(tables),flush=True)
 d=pd.concat(tables,ignore_index=True);s=pd.DataFrame(end)
 ix=['arm','model','task','seed','link']
 assert not d.duplicated(ix+['version']).any() and not s.duplicated(ix).any()
 before=read('paired_outcomes').query("method=='fedtwincast' and version==360").rename(columns={'panel':'arm'}).sort_values(ix)
 after=d.query('version==360').sort_values(ix)
 assert after.set_index(ix).index.equals(before.set_index(ix).index)
 for k,v in [('param_down','param_good'),('more','up'),('less','down'),('clients_fixed','fixed'),('clients_broken','broken'),('client_delta','delta_mean'),('worst_drop','worst_drop')]:
  np.testing.assert_allclose(after[v],before[k],rtol=1e-9,atol=1e-9)
 trace=s.set_index(ix).sort_index()
 checkpoints=d.groupby(ix)
 assert trace.index.equals(checkpoints.size().index)
 assert trace.points.eq(checkpoints.size()).all()
 for k,v in [('tested','n'),('paired_gain','param_good'),('accuracy_better','up'),('accuracy_worse','down'),('positive','fixed'),('negative','broken')]:
  assert trace[k].eq(checkpoints[v].sum()).all()
 assert trace.params_ever.eq(checkpoints.full_ever_parameter_better.max()).all()
 assert trace.paired_gain.le(trace.all_better).all()
 assert (trace.all_better+trace.all_worse).le(trace.total_parameter).all()
 assert (trace.ever_only_up+trace.ever_only_down+trace.ever_both+trace.always_unchanged).eq(trace.n).all()
 cols=[k for k in s if k not in ix+['points','fingerprint']]
 for keys,fname in [(['arm','model','task'],'units'),(['arm'],'total')]:
  out=s.groupby(keys)[cols].sum().reset_index()
  save(out,'life_'+fname)
 print(out[['arm','n','params_ever','tested','paired_gain','accuracy_better','accuracy_worse','accuracy_ever_down','ever_both','ever_only_up','ever_down1']].to_string(index=False))
 save(s,'life_trace')
 for name,g in [('total_curve',['arm']),('curve',['arm','model','task']),('seed',['arm','seed'])]:
  save(pool(d,g+['version']),'life_'+name)
if __name__=='__main__':main()
