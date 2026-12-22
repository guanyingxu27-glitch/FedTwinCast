"""Conditional service-rate crossover for two 360-round paths.
Use measured host/GPU time and accounted traffic. This is a sensitivity
calculation, never an empirical network latency or throughput measurement.
Assume transmission is serialized on one constant-rate link, all bytes
have equal cost, and there is no additional propagation or overlap.
"""
import pandas as pd
import numpy as np
from pathlib import Path
R=Path(__file__).resolve().parent/'tables/review'
K=['model','task','seed']
def pairs(t):
 v=t.loc[t['round']==360].copy()
 assert not v.duplicated(K+['method']).any()
 spot=['init_B','up_B','down_B','feedback_B','total_B','elapsed_s','fit_s']
 left=v.loc[v.method=='right',K+spot]
 right=v.loc[v.method=='fedtwincast',K+spot]
 d=left.merge(right,on=K,suffixes=('_full','_ftc'),validate='one_to_one')
 assert len(d)==len(left)==len(right)
 for m in ['init_B','up_B','down_B','feedback_B','total_B']:
  d['saved_'+m]=d[m+'_full']-d[m+'_ftc']
 assert (d.saved_up_B==0).all()
 assert np.array_equal(d.saved_total_B,d.saved_up_B+d.saved_init_B+d.saved_down_B+d.saved_feedback_B)
 elapsed=d.elapsed_s_ftc-d.elapsed_s_full
 assert (d.saved_total_B>0).all()and(elapsed>0).all()
 d['extra_s']=elapsed
 d['equal_rate_Mbps']=8e-6*d.saved_total_B/elapsed
 t0=d.elapsed_s_full+8e-6*d.total_B_full/d.equal_rate_Mbps
 t1=d.elapsed_s_ftc+8e-6*d.total_B_ftc/d.equal_rate_Mbps
 np.testing.assert_allclose(t0,t1,rtol=2e-15,atol=3.e-12)
 d['modeled_time_at_crossing_s']=t0
 for f in (0.5,2.0):
  r=d.equal_rate_Mbps*f
  assert np.all(((d.elapsed_s_full+8e-6*d.total_B_full/r)-(d.elapsed_s_ftc+8e-6*d.total_B_ftc/r))*(1-f)>0)
 return d.sort_values(K)
def run():
 t=pd.read_csv(R/'elapsed_curves.csv')
 assert len(t)==360*66
 d=pairs(t)
 assert len(d)==36 and set(d.seed)==set(range(62001,62007))
 assert d.groupby('model').size().eq(18).all()
 u=d.groupby('model',as_index=False).agg(n=('seed','size'),bytes_min=('saved_total_B','min'),bytes_max=('saved_total_B','max'),
  extra_s=('extra_s','median'),low_Mbps=('equal_rate_Mbps','min'),median_Mbps=('equal_rate_Mbps','median'),high_Mbps=('equal_rate_Mbps','max'))
 print(u.round(4).to_string(index=False))
 for body,name in [(d,'pairs'),(u,'summary')]:
  p=R/('rate_crossover_'+name+'.csv')
  assert p.resolve()==p
  body.to_csv(p,index=False,encoding='utf-8-sig')
if __name__=='__main__':
 run()
