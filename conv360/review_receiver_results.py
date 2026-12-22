"""Receiver implementation check on a single pinned CPU, matched by terminal and packet set."""
from review_comm import *
from itertools import product
import sys
script=Z/'scripts/review_receiver.py';plan=Z/'scripts/review_receiver_plan.json'
config=json.loads(plan.read_text())
ident=['model','task','seed','link','receiver']
groups=['model','layout','method']
def collect(full=True,sizes=None):
 frames=[];runs=[];libraries={}
 for model,task,seed in product(sizes or config['targets'],config['tasks'] if full else ['banking'],config['seeds'] if full else [62001]):
  stem=f'{model}_{task}_{seed}';k='receiver_'+stem+('' if full else '_pilot')
  u=benchmeta(k);src=benchmeta('task30_'+stem)
  assert digest(script.read_bytes())==u['entry'] and digest(plan.read_bytes())==u['protocol']
  assert u['source']==src['sha'] and u['thread_count']==1 and len(u['cpus'])==1
  assert u['probe']==(not full)
  if full:assert u['prior'][0]<u['after'][0]
  val=aggregate(k,'receiver')
  assert (val.model==model).all() and (val.seed==seed).all() and (val.task==task).all()
  assert set(val.method)==set(config['methods']) and set(val.layout)==set(config['implementations'])
  assert sorted(val.profile.unique())==config['profiles'][:6 if full else 1]
  assert set(val.terminal)==set(range(24)) and len(val)==(6 if full else 1)*24*18
  assert u['libs']==libraries.setdefault(model,u['libs'])
  assert set(u['libs'])=={'baseline','broadcast','cellular','dual','local_projection'}
  frames.append(val.rename(columns={'profile':'link','terminal':'receiver'}))
  runs.append(dict(model=model,task=task,seed=seed,cpu=u['cpu'].strip(),cpu_id=u['cpus'][0],sha=u['sha'],source=u['source'],
                   threads=u['thread_count'],code=u['entry'],protocol=u['protocol'],**u['libs']))
 d=pd.concat(frames,ignore_index=True)
 d['bits']=d.bits.astype('str').str.zfill(10)
 valid=d.bits.str.fullmatch('[01]{10}')
 a=np.array([list(s)for s in d.bits],dtype=np.int64)
 assert valid.all()and (a.sum(1)==d.counts).all()and (a@(56+192*np.array([1,1,3,6]+[5]*6))==d.arrived).all()
 assert (d.time_ns>0).all()and d[['cache_diff','work_diff']].max().max()<1e-10
 assert not d.duplicated(ident+['layout','method','rep']).any()and not d.duplicated(ident+['rep','order']).any()
 assert d.groupby(ident).bits.nunique().max()==1
 assert set(d.rep)=={0,1,2} and set(d.order)==set(range(6))
 stage=d.groupby(ident+['layout','method','counts','bits','arrived','changed'],as_index=False).agg(
   ms=('time_ns','median'),n=('order','size'),cache_diff=('cache_diff','max'),work_diff=('work_diff','max'))
 assert (stage.n==3).all()
 stage['ms']/=1.e6
 task=pd.read_csv(Z/'tables/review/shared_devices.csv').query("panel=='balanced' and method in ('baseline','fedtwincast','local_projection')")
 z=stage.merge(task[ident+['method','difference','reward','decline','worse_param']],on=ident+['method'],how='inner',validate='many_to_one')
 assert len(z)==len(stage) and not z.worse_param.any()
 assert (z.reward.astype(int)==z.changed).all()
 assert z.groupby(ident+['method']).changed.nunique().max()==1
 q=z.pivot(index=ident+['layout','counts','bits'],columns='method',values='ms').reset_index()
 q['premium_ms']=q.fedtwincast-q.baseline
 q['over_local_ms']=q.fedtwincast-q.local_projection
 q['local_premium_ms']=q.local_projection-q.baseline
 q['quicker']=q.over_local_ms<0
 per=z.groupby(groups,as_index=False).agg(n=('ms','size'),median_ms=('ms','median'),p95_ms=('ms',p95),mean_ms=('ms','mean'),max_ms=('ms','max'),
     modified=('changed','sum'),drops=('decline','sum'),peak_cache=('cache_diff','max'),peak_work=('work_diff','max'))
 delta=q.groupby(['model','layout'],as_index=False).agg(n=('premium_ms','size'),quicker=('quicker','sum'),median_over_raw=('premium_ms','median'),
    median_over_local=('over_local_ms','median'),mean_over_local=('over_local_ms','mean'),p95_over_local=('over_local_ms',p95))
 print(per[['model','layout','method','n','median_ms','p95_ms','modified','drops']].round(4).to_string(index=False))
 print(delta.round(4).to_string(index=False))
 print('Max deviations',d.cache_diff.max(),d.work_diff.max())
 if full and set(sizes or config['targets'])==set(config['targets']):
  assert len(d)==93312 and len(q)==10368 and len(per)==12 and len(z)==31104
  save(pd.DataFrame(runs),'receiver_runs');save(d,'receiver_samples');save(z,'receiver_matched');save(q,'receiver_pairs')
  save(per,'receiver_summary');save(delta,'receiver_delta')
  save(z.groupby(groups+['counts'],as_index=False).agg(n=('ms','size'),median_ms=('ms','median'),p95_ms=('ms',p95),mean_ms=('ms','mean')),'receiver_packets')
  save(z.groupby(groups+['task','seed'],as_index=False).agg(n=('ms','size'),median_ms=('ms','median'),p95_ms=('ms',p95),mean_ms=('ms','mean')),'receiver_seeds')
if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--models',choices=config['targets'],nargs='+')
 ap.add_argument('--pilot',action='store_true')
 opt=ap.parse_args();collect(not opt.pilot,opt.models)
