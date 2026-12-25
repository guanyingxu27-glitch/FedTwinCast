if not __debug__:raise SystemExit('Run with assertions enabled')
from pathlib import Path
import sys,json,hashlib,itertools
import numpy as np,pandas as pd
home=Path(__file__).resolve().parents[1];T=home/'tables'
results=home/'evidence/table4';A=[]
taps=[8,16,24]
def sig(f):return hashlib.sha256(f.read_bytes()).hexdigest()
metrics=['accuracy','macro_f1','param','param_worse','client_drops','correct','new','fix','decline_volume']
header=sig(home/'code/table4.py')
for fp in sorted(results.glob('*/*.npz')):
 h=json.loads(fp.with_suffix('.json').read_text())
 assert h['src']==header and h['sha']==sig(fp)
 task,sd,tag=fp.stem.split('_')
 with np.load(fp)as z:
  y=z['y'];who=z['who'];pr=z['pred'].astype('i4');par=z['loss'];methods=list(map(str,z['methods']));fees=z['fees']
 assert list(methods)==['baseline','mean','full','singleton','fedtwincast','local_projection','svd_rs','mtdc_rs','tq_mse','complete']
 assert pr.shape==(24,10,len(y))and y.min()>=0 and np.all(pr[:13,4]==pr[:13,0])
 assert np.all(pr[:13,3]==pr[:13,0]) and int(tag)%3==1 and 62001<=int(sd)<=62006
 counts=np.bincount(who)
 assert counts.sum()==len(y) and len(counts)==24 and counts.max()-counts.min()<=1
 bins=np.bincount(y);k=len(bins)
 for t in range(24):
  hits=pr[t]==y
  base=np.bincount(who[hits[0]],minlength=24)
  for j,name in enumerate(methods):
   u=pr[t,j]
   true=hits[j];good=np.bincount(who[true],minlength=24)
   assert len(u)==len(y)and good.sum()==true.sum()
   tp=np.bincount(y[true],minlength=k);pos=np.bincount(u,minlength=k)
   f1=np.mean(2*tp[bins>0]/(pos+bins)[bins>0])
   before=par[t,0]
   f=[8432,*([fees[4]/24]*4),8432,9584,9584,9264,np.nan][j]
   row=dict(task=task,seed=int(sd),panel=int(tag),version=t+1,iteration=5*(t+1),method=name,queries=len(y),correct=int(true.sum()),
     accuracy=100*float(true.mean()),macro_f1=100*f1,diff_pp=100*(true.mean()-hits[0].mean()),
     param=float(par[t,j].mean()) if j<9 else np.nan,param_worse=int((par[t,j]>before).sum())if j<9 else np.nan,
     client_drops=int((good<base).sum()),client_improve=int((good>base).sum()),decline_volume=int(np.maximum(base-good,0).sum()),
     fix=int((true&~hits[0]).sum()),new=int((~true&hits[0]).sum()),fees=f)
   A.append(row)
data=pd.DataFrame(A)
assert len(data)==108*240 and data.duplicated(['task','seed','panel','version','method']).sum()==0
if len(sys.argv)>1:
 check=pd.read_csv(sys.argv[1]);check=check[check.link.eq('cell30')]
 key=['task','seed','panel','version','method']
 assert len(check)==3240 and not check.duplicated(key).any()
 x=data.merge(check,on=key,validate='one_to_one',suffixes=('_new','_prior'))
 assert len(x)==len(check)
 assert np.array_equal(x.correct_new,x.correct_prior) and np.array_equal(x.fixes,x.fix) and np.array_equal(x.new_errors,x.new)
 assert np.allclose(x.accuracy_new,x.accuracy_prior,rtol=0,atol=2e-12)
 assert np.allclose(x.macro_f1,x.f1,rtol=0,atol=2e-12)
data.to_csv(T/'table4_all.csv.gz',index=False,compression={'method':'gzip','mtime':0},float_format='%.12g')
ag=dict(accuracy=('accuracy','mean'),macro_f1=('macro_f1','mean'),correct=('correct','sum'),support=('queries','sum'),
 param=('param','mean'),drops=('client_drops','sum'),ups=('client_improve','sum'),losscount=('decline_volume','sum'),fixes=('fix','sum'),new_errors=('new','sum'),mean_B=('fees','mean'))
curves=data.groupby(['task','method','version','iteration']).agg(**ag).reset_index()
curves.to_csv(T/'table4_curves.csv',index=False,float_format='%.12g')
idx=np.asarray(list(itertools.product(range(6),repeat=6)))
regs=[];contr=[]
for window,lb,ub in [('all',1,24),('before',1,13),('active',14,24),('terminal',24,24)]:
 part=data.loc[data.version.between(lb,ub)]
 res=part.groupby(['task','method']).agg(**ag).reset_index();res['window']=window
 regs.append(res)
 for task,g in part.groupby('task'):
  d=g.groupby(['seed','method']).accuracy.mean().unstack()
  q=g.groupby(['method','version']).accuracy.mean().unstack('method')
  for cmp in ['baseline','singleton','local_projection','svd_rs','mtdc_rs','tq_mse','complete']:
   a=(d.fedtwincast-d[cmp]).to_numpy();c=q.fedtwincast-q[cmp]
   lo,hi=np.percentile(a[idx].mean(1),[2.5,97.5])
   pt=res.loc[res.task.eq(task)].set_index('method')
   contr.append(dict(task=task,window=window,comparator=cmp,delta_pp=a.mean(),lo=lo,hi=hi,better=int((c>1e-10).sum()),same=int((abs(c)<=1e-10).sum()),worse=int((c<-1e-10).sum()),net=int(pt.correct.fedtwincast-pt.loc[cmp,'correct']),queries=int(pt.support.fedtwincast)))
out=pd.concat(regs,ignore_index=True)
out.to_csv(T/'table4_windows.csv',index=False,float_format='%.12g')
pd.DataFrame(contr).to_csv(T/'table4_contrasts.csv',index=False,float_format='%.12g')
print('Matched archived checkpoints',108*10*3,'new cells',108*10*21)
print(out[out.method.isin(['fedtwincast','singleton','baseline','local_projection'])].pivot(index=['window','task'],columns='method',values='accuracy').round(5).to_string())
