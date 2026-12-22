"""Conditional replay: if stored service times were unchanged under a delayed start,
roll forward all unfinished work. No additional network delays are claimed as observations.
"""
from review_tails import *
def main():
 keys=['model','task','seed','link']
 d=read('cycles').sort_values(keys+['version']).reset_index(drop=True)
 t=d.cycle_ms.to_numpy().reshape(-1,11)
 assert t.shape==(216,11)and np.array_equal(d.version.to_numpy(),np.tile(np.arange(14,25),216))
 # For each suffix ending in j, its average work plus constant unobserved
 # delay must be strictly below the period. This is equivalent to FIFO.
 limits=np.empty_like(t)
 for j in range(11):
  limits[:,j]=1000-np.stack([t[:,k:j+1].mean(axis=1)for k in range(j+1)]).max(axis=0)
 def completion(offset):
  a=t+offset
  for j in range(1,11):a[:,j]+=np.maximum(0.,a[:,j-1]-1000)
  assert np.array_equal(a<1000,limits>offset)
  return a
 v=completion(0.)
 assert (v[:,0]>=1000).sum()==12 and np.all(v[:,1:]<1000)
 e=d[keys+['version','phase','cycle_ms']].copy()
 e['wait_ms']=(v-t).ravel();e['elapsed_ms']=v.ravel()
 e['limit_ms']=limits.ravel()
 e['miss']=e.elapsed_ms>=1000
 assert (e.miss==~d.inside).all()
 save(e,'carry_delays')
 stats=[]
 for tag,g in e.groupby(['model','phase']):
  stats.append(dict(model=tag[0],phase=tag[1],events=len(g),waited=(g.wait_ms>0).sum(),missed=g.miss.sum(),latest=g.elapsed_ms.max(),max_backlog=g.wait_ms.max(),
      lowest_margin=g.limit_ms.min(),median_margin=g.limit_ms.median(),p05_margin=g.limit_ms.quantile(.05)))
 for x in range(0,601,5):completion(x)
 s=pd.DataFrame(stats)
 save(s,'carry_phases');print(s.round(3).to_string(index=False))
 print(e.groupby('phase').agg({'limit_ms':['min','median'],'wait_ms':['max','mean'],'miss':'sum','elapsed_ms':'max'}).round(4))
if __name__=='__main__':main()
