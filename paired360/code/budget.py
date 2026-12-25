if not __debug__:raise SystemExit('Run with assertions enabled')
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
home=Path(__file__).resolve().parents[1]
out=home/'tables';out.mkdir(exist_ok=True)
source=home/'evidence/capacity'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
ledger=[];meta=[]
for f in sorted(source.glob('*.npz')):
 info=json.loads(f.with_suffix('.json').read_bytes())
 assert info['src']==sha(home/'code/capacity.py') and info['sha']==sha(f)
 assert info['groups']==360 and info['first_unrepresentable']is None
 with np.load(f)as v:
  df=pd.DataFrame(v['ledger'],columns=v['columns']);frames=v['frames']
  assert len(df)>=359 and np.unique(v['roster']).size==int(info['n'])
 n=info['n'];fixed=8432+40+n*41;plain=(10*n+7)//8
 for b,x in df.groupby('payload'):
  assert x.tau.to_list()==list(range(1,360))and np.array_equal(frames[:-1],x.report)
  assert (x.prepaid.diff().fillna(x.paid)==x.paid).all()
  assert (x.cumulative==360*fixed+x.prepaid+x.report.cumsum()+x['current']+(359-x.tau)*plain).all()
  assert (x.raw_cumulative==360*(fixed+plain)).all()
  assert (x['current']==plain+x['tail']).all()
  assert np.array_equal(x.peak,np.maximum((x.report+x.paid).cummax(),x['current']))
  assert np.array_equal(x.online,(x.peak<=b).astype(int))
  assert np.array_equal(x.no_prepay,((x.old_no_prepay+plain<=b)&(x.report.cummax()<=b)).astype(int))
  if b in (128,9584-fixed):assert np.array_equal(x.verified,x.online)
 df['fixed']=fixed
 df['raw_peak']=fixed+plain
 df['peak_total']=fixed+df.peak
 df['overhead_vs_full']=df.cumulative-df.raw_cumulative
 df['independent_cost']=360*8432
 ledger.append(df);meta.append(info)
D=pd.concat(ledger,ignore_index=True)
assert len(meta)==120 and len(D.drop_duplicates(['n','panel','payload','tau']))==len(D)
D.to_csv(out/'capacity_by_request.csv.gz',index=False,compression={'method':'gzip','mtime':0})
agg=[]
for n in (12,24,25,26,27,32,48,96):
 fixed=8432+40+41*n;plain=(n*10+7)//8
 for cap,protocol in [(9584-fixed,'fixed budget'),(128,'fixed ACK')]+([(c,'sensitivity')for c in (30,32,40,48,64,96,192,256)] if n==24 else []):
  short=cap<plain
  val=dict(n=n,scope=protocol,total_cap_B=fixed+cap,frame_fixed_B=fixed,bitmap_B=plain,ACK_available_B=cap,tail_B=cap-plain,raw_min_B=fixed+plain,
       feasible_frame=int(not short),designs=15*359)
  if short:agg.append(dict(**val,online=0,no_pre=0,tested=0));continue
  x=D.loc[D.n.eq(n)&D.payload.eq(cap)]
  assert len(x)==val['designs']
  g=x[x.online.eq(1)];a=x[x.tau.eq(12)];u=a[a.online.eq(1)]
  late=x[x.tau.eq(358)]
  agg.append(dict(**val,online=int(x.online.sum()),no_pre=int(x.no_prepay.sum()),tested=len(x),verified=x.verified.sum(),
    max_measured_B=g.peak_total.max(),avg_measured_B=g.cumulative.mean()/360,prepaid_max=g.prepaid.max(),avg_diff_B=g.overhead_vs_full.mean(),
    tau12_exact=int(a.online.sum()),tau12_no_pre=int(a.no_prepay.sum()),tau12_max_prepaid=u.prepaid.max(),tau12_peak_B=u.peak_total.max(),
    tau12_mean_B=u.cumulative.mean(),tau12_vs_full=u.overhead_vs_full.mean(),tau12_extra_vs_local=u.cumulative.mean()-8432*360,
    tau358_exact=int(late.online.sum()),tau358_no_pre=int(late.no_prepay.sum()),tau358_delta_B=late.loc[late.online.eq(1),'overhead_vs_full'].mean(),
    zero_pre_delta_max_B=(x.old_no_prepay-x.remain).clip(lower=0).max(),prepaid_fails=int(len(x)-len(g))))
r=pd.DataFrame(agg)
r.to_csv(out/'capacity_summary.csv',index=False,float_format='%.9g')
v=D.loc[D.n.eq(24)&D.payload.eq(128)].copy()
by=v.groupby('tau').agg(total=('panel','size'),fits=('online','sum'),no_pre=('no_prepay','sum'),max_B=('peak_total','max'),max_unpaid=('old_no_prepay','max'),
   max_paid=('prepaid','max'),median_paid=('prepaid','median'),mean_B=('cumulative','mean'),vs_full=('overhead_vs_full','mean'),min_vs_full=('overhead_vs_full','min'),max_vs_full=('overhead_vs_full','max'),larger=('overhead_vs_full',lambda x:int((x>0).sum())))
by.to_csv(out/'capacity_24.csv')
assert len(by)==359 and by.total.sum()==5385
fees=v[v.tau.eq(12)].sort_values('panel')
fees.to_csv(out/'traffic_360.csv',index=False)
print('actual budget',len(v),by.fits.sum(),by.no_pre.sum(),int(by.max_B.max()),fees.cumulative.mean(),int(fees.peak_total.max()),'vs full',fees.overhead_vs_full.mean())
print('gain vs raw range',int(v.overhead_vs_full.min()),int(v.overhead_vs_full.max()),'more',int((v.overhead_vs_full>0).sum()),'feasible tau at continuous maximum',r[r.n.eq(24)][['ACK_available_B','online','no_pre']].values.tolist())
