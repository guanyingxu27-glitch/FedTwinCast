"""Service ledger and boundary statistics. No new task scoring or fitted parameters."""
from review_clients import A,Z,R,save,digest
from dataclasses import dataclass
import os,numpy as np,pandas as pd,zipfile,json,io,tarfile,csv
SD=Z/'results/analysis/review/bench'
def aggregate(label,k):
 f=SD/(label+'.npz');m=json.loads(f.with_suffix('.json').read_text())
 assert m['plan']==digest((Z/'scripts/review_plan.json').read_bytes()) and digest(f.read_bytes())==m['sha']
 with np.load(f,allow_pickle=False)as t:return pd.read_csv(io.BytesIO(t[k].tobytes()))
def benchmeta(label):
 return json.loads((SD/(label+'.json')).read_text())
def p95(x):return x.quantile(.95)
def pooled(x,group,fn):
 out=[]
 for name,w in x.groupby(group,sort=True):
  row=dict(zip(group,name if isinstance(name,tuple)else [name]))
  row.update(fn(w));out.append(row)
 return pd.DataFrame(out)
def summary(v):
 w=v.query('feasible==1')
 codes=w[w.processing_ms>=0]
 raw=(41*v.n+40+v.plain)*24
 return dict(requests=len(v),valid=len(w),peak_oversize=(v.peak>v.cap).sum(),dp_feasible=v.dp.ge(0).sum(),
             dp_equal=int(w.paid.eq(w.dp).sum()),dp_max=w.excess.max(),dp_mean=w.excess.mean(),
             no_prepay=int(v.no_pre_ok.sum()),one_ack_pct=100*v.feasible.mean(),unpaid_pct=100*v.no_pre_ok.mean(),
             no_prepay_extra_lb=v.naive_extra.mean(),extra_max=v.naive_extra.max(),largest_shortfall=np.maximum(0,v.no_pre-v.cap).max(),
             ack_mean_B=w.ack_wire.mean(),ack_peak_B=w.ack_wire.max(),mean_paid=w.paid.mean(),max_paid=w.paid.max(),
             prepay_positive=int((w.paid>0).sum()),per_round_max_B=(w.peak+41*w.n+40).max(),
             reference_feedback_B=raw.mean(),feedback_B=w.cum_feedback.mean(),per_round_feedback_B=w.cum_feedback.mean()/24,
             full_B=w.cum_system.mean(),reference_full_B=raw.mean()+8432*24,maximum_total_budget_B=(8432+41*v.n+40+v.cap).iloc[0],
             confirm_process_mean_ms=codes.processing_ms.mean(),confirm_process_p95_ms=p95(codes.processing_ms),timed_cases=len(codes),
             packet_loss=v.loss.mean(),lower_gap=(w.paid-w.lower).max(),causal_tail_max=w['tail'].max(),
             raw_minus_group_pre_tail_B=(w.plain*24-w.cum_payload).mean(),split_overhead_max=(w.paid+w['tail']-w.full_width).max(),
             sum_feedback_minus_no_pre=(w.paid+w['tail']-w.full_width).mean())
def audit():
 cases=['size12','size24','size48','size96','synthetic','deadlines']
 a=pd.concat([aggregate(t,'ack')for t in cases],ignore_index=True)
 frames=pd.concat([aggregate(t,'frames')for t in cases],ignore_index=True)
 clocks=pd.concat([aggregate(t,'cost')for t in cases],ignore_index=True)
 assert len(a)==6900+1380 and not a.duplicated(['n','cap','panel','family','tau']).any()
 assert a.query("n==96 and cap<120").feasible.eq(0).all()
 ok=a.query('feasible==1')
 assert (ok.paid==ok.dp).all() and ok.peak.le(ok.cap).all() and (ok['tail']+ok.plain==ok.ack_payload).all()
 # Original data: exact per-instance recheck of 1035 overlaps with earlier offline DP and the byte ledger.
 old=pd.read_csv(R/'evidence/analysis/feedback_all.csv').query('n==24')
 sub=a.query("n==24 and family=='gnb' and cap<=128")
 z=sub.merge(old,left_on=['panel','tau','cap'],right_on=['profile','tau','cap'],validate='one_to_one')
 assert len(z)==1035
 for k in ('b','tail','ack_wire','paid'):assert z[k+'_x'].eq(z[k+'_y']).all()
 assert z.cum_system.eq(z.full).all()
 dp=pd.read_csv(Z/'results/analysis/prepayment_dp.csv')
 z=sub.merge(dp,left_on=['panel','tau','cap'],right_on=['link','round','capacity'],validate='one_to_one')
 assert len(z)==1035 and z.exact_min.eq(z.dp).all()
 # CellReplay: the recorded cost in Table 4 corresponds to the twelfth request (13th ACK).
 ctl=pd.read_csv(R/'evidence/analysis/cell_profiles.csv').query("task=='massive' and method=='fedtwincast'")
 for r in ctl.itertuples():
  p=a[(a.family==f'cell{r.deadline}')&(a.tau==12)&(a.panel==r.profile//3)]
  assert len(p)==1 and abs(p.cum_system.iloc[0]-24*r.mean_wire_b)<1e-6
 for c in ['paid','tail','ack_payload','ack_wire','cum_feedback','cum_system','peak','full_width']:
  assert a[c].notna().all()
 groups=['family','n','cap']
 by=pooled(a,groups,summary);at=pooled(a,groups+['tau'],summary)
 save(by,'service_summary');save(at,'service_requests');save(a,'service_all')
 save(frames,'service_radices');save(clocks,'service_runs')
 w=by.query("family=='gnb'")
 print('Service',w[['requests','valid','dp_equal','no_prepay']].sum().to_dict())
 print(w.query("n==24")[['cap','valid','max_paid','no_prepay','sum_feedback_minus_no_pre','full_B']].round(3).to_string(index=False))
 xx=[]
 for n in [12,24,48,96]:
  events=aggregate(f'loop{n}','local')
  base=a.query("family=='gnb' and n==@n and cap==128")
  check=base.merge(events,on=['n','panel','tau'],validate='one_to_one')
  assert len(check)==345 and check.ack_wire.eq(check.wire).all() and check.paid.eq(check.bytes_pre).all()
  events['maxrss_MiB']=benchmeta(f'loop{n}')['peak_rss_kib']/1024
  xx.append(events)
 dd=pd.concat(xx,ignore_index=True)
 def table(w):
  return dict(samples=len(w),mean=w.local_ms.mean(),p50=w.local_ms.median(),p95=p95(w.local_ms),p99=w.local_ms.quantile(.99),peak=w.local_ms.max(),
      decode_ms=w.decode_ms.mean(),rank_ms=w.extract_ms.mean(),loopback_ms=w.loopback_ms.mean(),rss_mib=w.maxrss_MiB.max(),
      by_30ms_pct=100*w.local_ms.le(30).mean(),under_1s_pct=100*w.local_ms.lt(1000).mean(),raw_history_peak=w.raw_history_B.max())
 save(dd,'confirm_local');save(pooled(dd,['n','tau'],table),'confirm_by_version');save(pooled(dd,['n'],table),'confirm_latency')
 assert len(dd)==1380
def archived(name):
 manifest={k['relative_path']:k['remote_sha256']for k in csv.DictReader((R/'evidence/archive_index.csv').open(encoding='utf-8-sig'))}
 with tarfile.open(R/'results/reproduction_v1.tar.gz')as z:
  raw=z.extractfile(name).read();assert digest(raw)==manifest[name]
 with np.load(io.BytesIO(raw))as d:return {k:d[k]for k in d}
def boundary():
 allx=[]
 masks=archived('data/panels.npz')['mask']
 miss=100*(1.-masks.mean((1,2,3)))
 ind=miss.argsort().argsort()//5
 for m in ['q15','q30']:
  for t in ['massive','clinc','banking']:
   n=f'boundary_{m}_{t}';meta=benchmeta(n)
   assert meta['audit']==digest((Z/'scripts/review_bound.py').read_bytes())
   assert not meta['skipped']
   a=aggregate(n,'boundary')
   assert len(a)==45 and set(a.t)=={14,19,24}
   assert np.allclose(a.loss,miss[a.link])
   a['stratum']=np.array(['low','middle','high'])[ind[a.link]]
   allx.append(a)
 a=pd.concat(allx,ignore_index=True)
 assert len(a)==270 and not a.duplicated(['model','task','link','t']).any()
 def table(x):
  return dict(panels=x.link.nunique(),observed_min=x.loss.min(),observed_max=x.loss.max(),rays=len(x),positions=x.steps.sum(),
    mixed=x.mixed.sum(),pairs=x.pairs.sum(),direct_delta_abs=x.max_abs_delta.max(),
    bound_safe_avg=x.abs_safe.mean(),bound_safe_p95=p95(x.abs_safe),bound_safe_max=x.abs_safe.max(),
    bound_mean_avg=x.abs_mean.mean(),bound_mean_p95=p95(x.abs_mean),bound_mean_max=x.abs_mean.max(),
    count_bad=x.sign_mismatch.sum(),count_mean_bad=x.mean_disagree.sum(),n_admissible_gaps=(x.legal_safe!=x.legal_full).sum(),
    n_mean_gaps=(x.legal_mean!=x.legal_mean_full).sum())
 z=pooled(a,['model','stratum'],table)
 assert z.rays.eq(45).all() and z[['count_bad','count_mean_bad','n_admissible_gaps','n_mean_gaps']].sum().sum()==0
 save(a,'boundary_cases');save(z,'boundary_discrepancy')
 print('Boundary',table(a))
@dataclass
class Light:
    when:np.ndarray
    base:np.ndarray
    release:np.ndarray
def table(archive,name,need):
    rows=[]
    for raw in archive.open(name):
        a=list(map(int,raw.split()))
        if not (len(a)>2 and a[2]==0 and a[2:]==sorted(a[2:]) and a[1]>=0):raise ValueError(name)
        rows.append(a[:need+2]+[-1]*max(0,need+2-len(a)))
    c=np.array(rows,'i8')
    assert c[0,0]==0 and np.min(np.diff(c[:,0]))>0
    return Light(c[:,0],c[:,1],c[:,2:])
def service(data,time):
    j=np.searchsorted(data.when,time,'right')-1
    assert j.min()>=0 and j.max()<len(data.when)-1
    ratio=(time-data.when[j]).astype('f')/(data.when[j+1]-data.when[j]).astype('f')
    base=(data.base[j].astype('f')+ratio*(data.base[j+1]-data.base[j]).astype('f')).astype('i8')
    extra=data.release[j]
    d=base[...,None]+extra
    # A missing suffix would require the heavy-queue branch. Declare unserved
    # beyond the measured light train, log bounds, and verify held-out coverage.
    return np.where(extra<0,10**6,d),j

def opportunities():
 data=archived('data/timing.npz')
 original=R.parent/'burst_data/cellular-traces.zip'
 assert digest(original.read_bytes())=='1c69bfec9bea73814c56304ddd166c9975bbbd642e5d64428a06f6e57f395be3'
 rows=[]
 with zipfile.ZipFile(original)as src:
  for panel in range(6):
   i=panel*3;tag=str(data['tag'][i]);up=table(src,tag+'/up-delay-light-pdo',1)
   for deadline in (20,25,30,40,50):
    one=service(up,data['time'][i]+deadline)[0][:,:,0];full=one+deadline
    if deadline in (25,30,40):
     old=i+[25,30,40].index(deadline)
     assert np.array_equal(full,data['turnaround'][old])
    # The trace captures the mobile-to-edge hop only. The 24 virtual terminals use different trace windows.
    for tau in range(1,24):
     per=one[:,tau]
     rows.append(dict(panel=panel,tag=tag,deadline=deadline,tau=tau,uplink_mean=per.mean(),last_feedback=per.max(),
            complete_ms=per.max()+deadline,by_next=int(per.max()+deadline<1000),
            lost=100*(data['delivery'][i,:,tau]>deadline).mean()))
 x=pd.DataFrame(rows)
 v=pooled(x,['deadline'],lambda w:dict(cases=len(w),grant_mean=w.uplink_mean.mean(),
   last_mean=w.last_feedback.mean(),last_p95=p95(w.last_feedback),with_wait_mean=w.complete_ms.mean(),
   with_wait_p95=p95(w.complete_ms),by_next_pct=100*w.by_next.mean(),lost=w.lost.mean()))
 save(x,'cell_feedback_trace');save(v,'cell_feedback_summary')
 print(v[['deadline','last_mean','last_p95','with_wait_mean','with_wait_p95']].round(2).to_string(index=False))
if __name__=='__main__':audit();boundary();opportunities()
