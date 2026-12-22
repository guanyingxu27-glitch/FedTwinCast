"""Paired schedule sensitivity for the switch event only, using the same recorded path.
One estimate per frozen input and ordering. All samples retained. No claims about physical RTT."""
from review_comm import *
from itertools import product
def experiment():
 series=[]
 for model,task,sd in product(['q15','q30'],['massive','clinc','banking'],range(62001,62007)):
  code=f'{model}_{task}_{sd}'
  lab='isolated_'+code
  meta=benchmeta(lab)
  assert len(set(meta['cpus']))==2 and not meta['trial']
  assert meta['source']==benchmeta('task30_'+code)['sha']
  for key,src in [('study','review_overlap_plan.json'),('kernel','review_kernel.py'),('entry','review_isolated.py'),('discipline','review_isolated_plan.json'),('overlap','review_overlap.py')]:
   assert meta[key]==digest((Z/'scripts'/src).read_bytes())
  z=aggregate(lab,'series')
  assert len(z)==12 and z.model.eq(model).all() and z.task.eq(task).all() and z.seed.eq(sd).all()
  assert z.cores.value_counts().eq(6).all() and z.version.eq(14).all()and z[z.cores==2].order.value_counts().eq(3).all()
  assert meta['order_reversed'] and len(meta['records'])==7
  assert meta['cpus']==benchmeta('overlap_'+code)['cpus']
  assert np.all(np.diff([row[0] for row in meta['records']])>0)
  series.append(z)
 v=pd.concat(series,ignore_index=True);keys=['model','task','seed','link','version']
 base=pd.read_csv(A/'cycles.csv').query('version==14')
 assert len(base)==216
 v=v.merge(base[keys+['wire_sha','complete_ms','screens']],on=keys+['wire_sha','screens'],validate='many_to_one')
 assert len(v)==432 and v.groupby(keys).size().eq(2).all()
 ref=pd.read_csv(A/'overlap_raw.csv')
 paired=v.merge(ref,on=keys+['wire_sha','screens','cores'],suffixes=('_cold','_old'),validate='one_to_one')
 assert len(paired)==432 and (paired.order_cold+paired.order_old).eq(1).all()
 d=['ack_pack','ack_parse','critical','replay','fit','test','packing']
 np.testing.assert_allclose(v[d].sum(axis=1),v.total_cpu)
 v['cycle_ms']=v.total_cpu+v.complete_ms
 p=v[v.cores.eq(1)].set_index(keys).sort_index()
 q=v[v.cores.eq(2)].set_index(keys).sort_index()
 assert p.index.equals(q.index) and (p.order+q.order).eq(1).all()
 pairs=pd.DataFrame(dict(first=np.where(p.order.values==0,'serial','threaded'),serial_ms=p.cycle_ms,paired_ms=q.cycle_ms,
   critical_alone=p.critical,critical_together=q.critical,saved_ms=p.cycle_ms-q.cycle_ms,
   serial_ok=p.cycle_ms.lt(1000),paired_ok=q.cycle_ms.lt(1000),switch_in=p.cycle_ms.ge(1000)&q.cycle_ms.lt(1000),
   switch_out=p.cycle_ms.lt(1000)&q.cycle_ms.ge(1000),headroom=1000-q.cycle_ms)).reset_index()
 def report(z):
  return dict(n=len(z),serial_p50=z.serial_ms.median(),serial_p95=p95(z.serial_ms),serial_max=z.serial_ms.max(),
      overlap_p50=z.paired_ms.median(),overlap_p95=p95(z.paired_ms),overlap_max=z.paired_ms.max(),
      median_difference=z.saved_ms.median(),faster=z.saved_ms.gt(0).sum(),
      saved_mean=z.saved_ms.mean(),miss_serial=(~z.serial_ok).sum(),miss_overlap=(~z.paired_ok).sum(),
      recovered=z.switch_in.sum(),lost=z.switch_out.sum(),minimum_spare=z.headroom.min())
 save(v,'isolated_raw');save(pairs,'isolated_pairs')
 out=pooled(pairs,['model'],report);save(out,'isolated_result')
 save(pooled(pairs,['model','task'],report),'isolated_tasks');save(pooled(pairs,['model','first'],report),'isolated_order')
 print(out.round(2).to_string(index=False))
if __name__=='__main__':experiment()
