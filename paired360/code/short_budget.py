if not __debug__:raise SystemExit('Run with assertions enabled')
from pathlib import Path
import sys
import numpy as np,pandas as pd
home=Path(__file__).resolve().parents[1];T=home/'tables'
raw=Path(sys.argv[1]) if len(sys.argv)>1 else home/'evidence/ledger'
def pick(file):
 d=pd.read_csv(raw/file)
 return d[(d.family=='cell30') & (d.n==24)]
f=pick('service_radices.csv')
q=pick('service_all.csv')
p=q.loc[(q.cap==128) & (q.tau==12)]
base=pd.read_csv(raw/'cell_ledger.csv')
assert len(p)==len(base)==6
records=[]
for x in p.itertuples():
 tag=x.panel*3+1
 old=base[base.link==tag].iloc[0]
 msgs=f.loc[(f.panel==x.panel)&(f.t<=x.tau)].sort_values('t')
 assert msgs.t.to_list()==list(range(1,13)) and msgs.report.sum()==old.group and (msgs.mask_hash==x.mask_hash).all()
 assert old.prepayment==x.paid==0 and old.remainder==x.tail and x.plain==30
 for t in range(1,25):
  group=int(msgs.report.iloc[t-1]) if t<=x.tau else 0
  history=x.tail if t==13 else 0
  bits=x.plain if t>=13 else 0
  payload=group+history+bits
  cost=8432+24*41+40+payload
  assert payload<=128 and cost<=9584
  records.append([tag,t,5*t,8432,24*41,40,group,0,history,bits,payload,cost])
 assert sum(v[-1] for v in records[-24:])==old.full==x.cum_system
 assert max(v[-1]for v in records[-24:])==old.peak_system
cols='panel version iteration down terminal fixed group prepaid history bitmaps payload total'.split()
a=pd.DataFrame(records,columns=cols);assert len(a)==144
a['cumulative']=a.groupby('panel').total.cumsum()
a.to_csv(T/'table4_protocol.csv',index=False)
d=pd.read_csv(T/'table4_all.csv.gz')
d=d.merge(a[['panel','version','total']],on=['panel','version'],validate='many_to_one')
flags=d.method.isin(['singleton','mean','full','fedtwincast'])
d['release_B']=d.fees.where(~flags,d.total)
d['average_B_24']=d.fees
assert np.allclose(d.groupby(['method','panel']).release_B.mean(),d.groupby(['method','panel']).fees.mean(),equal_nan=True)
d=d.drop(columns=['total','fees'])
d.to_csv(T/'table4_by_packet_log.csv.gz',index=False,compression={'method':'gzip','mtime':0},float_format='%.12g')
c=d.groupby(['task','method','version','iteration']).agg(release_B=('release_B','mean'),min_B=('release_B','min'),max_B=('release_B','max')).reset_index()
z=pd.read_csv(T/'table4_curves.csv').rename(columns={'mean_B':'average_B_24'}).merge(c,on=['task','method','version','iteration'],validate='one_to_one')
assert len(z)==720
z.to_csv(T/'table4_by_release.csv',index=False,float_format='%.12g')
print(a.assign(phase=np.select([a.version<=12,a.version==13],[1,2],default=3)).groupby('phase').total.agg(['count','min','mean','max']))
print('Actual B, 24 release mean',a.total.mean())
