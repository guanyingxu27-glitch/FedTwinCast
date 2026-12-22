"""Computational load and finite feedback timing.
Single pinned core on the given TMC replay node. Peak RSS is a process
high-water mark; do NOT subtract the two variants to infer per-tensor costs.
"""
from review_comm import *
from itertools import product
S=[12,24,48,96]
def logbk(p):return digest((Z/'scripts'/p).read_bytes())
def scale():
 ids=['size','n','phase','variant','t']
 bh=['size','n','variant','k']
 stages=[];scans=[];meta=[]
 for model,n,method in product(['q15','q30'],S,['base','tile']):
  fn=f'scale_{model}_{n}_{method}'
  q=benchmeta(fn)
  assert q['num']==n and q['variant']==method and len(q['cpu_ids'])==1
  assert all(q[k]==logbk('review_'+f+'.py')for k,f in zip(['source','kernel','tiling'],['scale','kernel','tile']))
  a=aggregate(fn,'stages');b=aggregate(fn,'kernels')
  assert len(a)==(120 if method=='base'else 60) and len(b)==100
  for mat in (a,b):assert mat['size'].eq(model).all() and mat.n.eq(n).all() and mat.variant.eq(method).all()
  stages.append(a);scans.append(b)
  meta.append(dict(file=fn,source=q['source'],library=q['kernel'],kernel=q['tiling'],sha=q['sha'],core=q['cpu_ids'][0],
    processor=q['cpu'].strip(),num=n,size=model,impl=method,py=q['python'],plan_sha=q['plans'],trial=q['ref']))
 v=pd.concat(stages,ignore_index=True);k=pd.concat(scans,ignore_index=True)
 assert (v.groupby(ids).size()==20).all() and (k.groupby(bh).size()==20).all()
 assert v.groupby(['size','n','t'])[['wire','coefficient_sha','screens','unique','groups','receiver_pkts']].nunique().eq(1).all().all()
 assert k.groupby(['size','n','k'])[['candidate_max','counts']].nunique().eq(1).all().all()
 assert (k.masks==(2**k.k)).all() and (k.evaluations==k.masks*k.n).all()
 assert (v.adapter_cache_bytes==v.n*32*2048*2*8).all()
 assert (v.nraw_bytes==v.n*(v.t-1)*10/8).all()
 cols=['state_ms','projection_ms','fit_ms','test_ms','serialize_ms']
 np.testing.assert_allclose(v[cols].sum(1),v.center_ms,rtol=1e-12)
 v['quota']=100*v.test_ms/v.center_ms
 v['rss_MiB']=v.peak_kib/1024
 v['cache_MiB']=v.adapter_cache_bytes/2**20
 v['projection_MiB']=v.projected_bytes/2**20
 k['total_ms']=k.coefficient_ms+k.enumerate_ms
 k['tile_MiB']=k.tile_bytes/2**20
 stat=lambda z: dict(runs=len(z),median=z.center_ms.median(),p95=p95(z.center_ms),mean=z.center_ms.mean(),
        worst=z.center_ms.max(),min=z.center_ms.min(),avg_screens=z.screens.mean(),test_share=z.quota.median(),
        receiver_p95=p95(z.receiver_ms),rss_max=z.rss_MiB.max(),cache=z.cache_MiB.mean(),history_B=z.nraw_bytes.mean(),
        projection=z.projection_MiB.mean(),**z[cols+['receiver_ms']].median().to_dict())
 score=lambda z:dict(count=len(z),masks=z.masks.max(),operations=z.evaluations.max(),median=z.total_ms.median(),
        p95=p95(z.total_ms),coeff_ms=z.coefficient_ms.median(),enum_ms=z.enumerate_ms.median(),enum_p95=p95(z.enumerate_ms),
        tile_MiB=z.tile_MiB.max(),coeff_KiB=z.coeff_bytes.max()/1024,mask_KiB=z.mask_bytes.max()/1024)
 save(pd.DataFrame(meta),'scale_sources');save(v,'scale_stages');save(k,'scale_masks')
 d=pooled(v,ids[:4],stat);save(d,'scale_timing')
 save(pooled(v,ids,stat),'scale_versions')
 d0=pooled(v,ids[1:4],stat);save(d0,'scale_pooled')
 save(pooled(k,bh,score),'scale_scans')
 d1=pooled(k.query("variant=='base'"),['n','k'],score);save(d1,'scale_scans_pooled')
 print(d0.query("phase=='steady'")[['n','variant','median','p95','test_share','receiver_ms','rss_max']].round(2).to_string(index=False))
 print(d1[d1.n==24][['k','coeff_ms','enum_ms','enum_p95','tile_MiB']].round(4).to_string(index=False))
def paired():
 ids=['n','panel','tau']
 m=[]
 for n in S:
  fn='paired_loop'+str(n)
  info=benchmeta(fn)
  assert all(info[k]==logbk('review_'+name+'.py')for k,name in [('arithmetic','fast'),('loop','loop_pair'),('service','sync')])
  m.append(aggregate(fn,'local'))
 v=pd.concat(m,ignore_index=True)
 assert not v.duplicated(ids+['implementation','repeat']).any()
 q=v.groupby(ids)
 assert len(q)==1380 and q.size().eq(6).all()
 assert (q[['payload','wire','digest','bytes_pre']].nunique()==1).all().all()
 assert (v.wire==v.payload+40).all() and (v.payload<=128).all()
 cols=['loopback_ms','extract_ms','decode_ms','local_ms']
 np.testing.assert_allclose(v.local_ms,v[cols[:3]].sum(1))
 x=v.groupby(ids+['implementation'],as_index=False)[cols+['payload','bytes_pre','wire']].median()
 g=pooled(x,['n','implementation'],lambda z:dict(requests=len(z),p50=z.local_ms.median(),avg=z.local_ms.mean(),
     p95=p95(z.local_ms),worst=z.local_ms.max(),p95decode=p95(z.decode_ms),p95extract=p95(z.extract_ms),
     mean_loopback=z.loopback_ms.mean(),mean_decode=z.decode_ms.mean(),puredecode_pct=100*z.decode_ms.sum()/z.local_ms.sum()))
 save(v,'loop_raw');save(x,'loop_medians');save(g,'loop_comparison')
 print(g[['n','implementation','avg','p95','worst']].round(3).to_string(index=False))
 y=pd.concat([aggregate('fast_'+code,'operations')for code in ('gnb','iid')],ignore_index=True)
 assert len(y)==2070 and not y.duplicated(['family']+ids).any()
 save(y,'codec_operations')
 ck=pooled(y,['family','n'],lambda z:dict(count=len(z),**{'p95_'+col:p95(z[col])for col in z if col.endswith('_ms')},
       **{'mean_'+col:z[col].mean()for col in z if col.endswith('_ms')}))
 save(ck,'codec_prefix')
if __name__=='__main__':
 scale();paired()
