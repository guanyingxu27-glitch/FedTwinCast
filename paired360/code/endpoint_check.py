if not __debug__:raise SystemExit('Run with assertions enabled')
import itertools
from pathlib import Path
import pandas as pd,numpy as np
a=Path(__file__).resolve().parents[1];T=a/'tables'
d=pd.read_csv(T/'table4_by_packet_log.csv.gz')
ix=np.asarray(list(itertools.product(range(6),repeat=6)))
out=[]
assert (d.iteration==d.version*5).all()and len(d)==25920
for h in ['local_projection','singleton','baseline']:
 for tag,lo,hi in [('all',1,24),('before',1,13),('active',14,24),('terminal',24,24)]:
  p=d[d.version.between(lo,hi)]
  w=p.groupby(['seed','method'])[['correct','queries','client_drops','client_improve','decline_volume','new','fix']].sum().unstack()
  assert (w.queries[h]==w.queries.fedtwincast).all()
  total=int(w.queries[h].sum())
  for k in ['correct','client_drops','client_improve','decline_volume','new','fix']:
   r=w[k];v=(r.fedtwincast-r[h]).values
   b,e=np.percentile(v[ix].sum(1),[2.5,97.5])
   out.append(dict(window=tag,vs=h,outcome=k,replays=total,client_releases=108*24*(hi-lo+1),net=int(v.sum()),lo=b,hi=e,ftc=int(r.fedtwincast.sum()),control=int(r[h].sum())))
r=pd.DataFrame(out)
x=r.pivot(index=['vs','outcome'],columns='window',values='net')
assert (x['all']==x.active+x.before).all()

r.to_csv(T/'short_overall.csv',index=False)
print(r[(r.vs=='local_projection')&(r.outcome=='correct')].to_string(index=False))
