"""Trace propagation plus a sequential compute budget (not a physical latency)."""
from review_comm import *
import itertools
def cycles():
 parts=[]
 for size,task,sd in itertools.product(['q15','q30'],['massive','banking','clinc'],range(62001,62007)):
  code=f'{size}_{task}_{sd}'
  label='cycles_'+code;m=benchmeta(label)
  assert len(m['cpus'])==1 and not m['trial'] and m['source']==benchmeta('task30_'+code)['sha']
  for k,f in [('entry','review_cycles.py'),('kernel','review_kernel.py'),('study','review_cycles_plan.json')]:
   assert digest((Z/'scripts'/f).read_bytes())==m[k]
  g=aggregate(label,'series')
  assert g.model.eq(size).all()and g.task.eq(task).all()and g.seed.eq(sd).all()
  assert set(g.link)==set([1,4,7,10,13,16])and set(g.version)==set(range(14,25))and len(g)==66
  with np.load(SD/('task30_'+code+'.npz'),allow_pickle=False)as e:
   for r in g[g.version==24].itertuples():assert digest(e['u'+str(r.link)][4].tobytes())==r.wire_sha
  parts.append(g)
 q=pd.concat(parts,ignore_index=True)
 parts=['ack_pack','ack_parse','state','source','replay','fit','test','packing']
 assert len(q)==2376 and q.ack_version.eq(q.version-1).all() and not q.duplicated(['model','task','seed','link','version']).any()
 np.testing.assert_allclose(q[parts].sum(axis=1),q.total_cpu)
 radio=pd.read_csv(A/'cell_feedback_trace.csv').query("deadline==30")
 # tau+1 is the version of the fresh bitmap. v13 response is keyed by request after v12.
 radio['link']=3*radio.panel+1;radio['ack_version']=radio.tau+1
 q=q.merge(radio[['link','ack_version','complete_ms','last_feedback']],on=['link','ack_version'],how='left',validate='many_to_one')
 assert q.complete_ms.eq(30+q.last_feedback).all()
 assert q.ack_B.between(30,128).all() and q[q.version>14].ack_B.eq(30).all()
 wires=pd.read_csv(A/'cell_ledger.csv').set_index('link')
 for row in q[q.version==14].itertuples():assert row.ack_B+40==wires.ack_wire[row.link]
 q['cycle_ms']=q.complete_ms+q.total_cpu
 q['decision_ms']=q.replay+q.fit+q.test+q.packing
 q['cpu_share']=100*q.test/q.total_cpu
 q['margin_ms']=1000-q.cycle_ms
 q['phase']=np.where(q.version==14,'switch','later')
 q['inside']=q.cycle_ms<1000
 def report(w):
  times=['total_cpu','decision_ms','complete_ms','cycle_ms']+parts
  r=dict(n=len(w),inside=w.inside.sum(),miss=len(w)-w.inside.sum(),less_pct=100*w.inside.mean(),
    max_cycle=w.cycle_ms.max(),max_cpu=w.total_cpu.max(),peak_rss_mib=w.peak_KiB.max()/1024,
    p05_margin=w.margin_ms.quantile(.05),min_margin=w.margin_ms.min(),test_share=w.cpu_share.median())
  for m in times:
   r[m+'_p50']=w[m].median();r[m+'_p95']=p95(w[m]);r[m+'_mean']=w[m].mean()
  return r
 save(q,'cycles')
 for name,groups in [('model',['model','phase']),('task',['model','task','phase']),('aggregate',['phase']),('version',['model','version'])]:
  x=pooled(q,groups,report)
  save(x,'cycle_'+name)
  if name in ('model','aggregate'):
   print(x[groups+['n','inside','miss','source_p50','cycle_ms_p50','cycle_ms_p95','max_cycle','p05_margin']].round(2).to_string(index=False))
if __name__=='__main__':cycles()
