if not __debug__:raise SystemExit('Run with assertions enabled')
from pathlib import Path
from hashlib import sha256
import sys,json,itertools
import pandas as pd,numpy as np
base=Path(__file__).resolve().parents[1]
out=base/('work/diagnostics'if '--interim'in sys.argv else 'tables')
tab=base/'tables';spec=json.loads((base/'code/protocol.json').read_bytes())
with np.load(base/'evidence/masks360.npz')as a:
 f=a['feedback'].astype(int).T.copy()
fee0=8432
assert f.shape==(360,15)
c=pd.read_csv(tab/'capacity_by_request.csv.gz').query("n==24 and payload==128 and tau<=12").sort_values(['panel','tau'])
assert len(c)==180 and c.prepaid.eq(0).all()
assert np.array_equal(f[:12],c.report.to_numpy().reshape((15,12)).T+984+40)
assert np.array_equal(f[12],c[c.tau==12].current.to_numpy()+984+40)
assert (f[13:]==1054).all()
a=pd.read_csv(tab/'traffic_360.csv').sort_values('panel')
assert np.array_equal((f+fee0).sum(0),a.cumulative)and np.array_equal((f+fee0).max(0),a.peak_total)
radio=pd.DataFrame(dict(t=np.arange(1,361),base_B=fee0,mean_feedback=f.mean(1),min_B=fee0+f.min(1),max_B=fee0+f.max(1),mean_B=fee0+f.mean(1),cumulative=(fee0+f).cumsum(0).mean(1)))
radio.to_csv(tab/'wire_per_release.csv',index=False,float_format='%.14g')
w=pd.read_csv(out/'time_point.csv')
v=pd.read_csv(out/'long_total.csv')
trace=pd.read_csv(out/'trace_windows.csv.gz')
orient=['Original','Single','FedTwinCast','Local projection']
def export(name,q):q.to_csv(out/(name+'.csv'),index=False,float_format='%.14g')
win=['full','before','active','terminal']
collect=[];counts=[]
w=w.set_index(['method','t'])
for cmp in ['Single','Local projection','Original']:
 y=w.loc[cmp].sort_index()
 x=w.loc['FedTwinCast'].sort_index()
 assert np.array_equal(y.index,np.arange(1,361))and np.all(x.hits-y.hits==y.net)and np.all(x.dec-y.dec==y.to_down-y.from_down)
 d=pd.DataFrame(dict(vs=cmp,requests=y.requests,exposures=y.exposure,ftc_correct=x.hits,control_correct=y.hits,fixed=y.fixed,new_errors=y.added,net=y.net,cumulative=y.net.cumsum(),ftc_dec=x.dec,control_dec=y.dec,ftc_gross=x['drop'],control_gross=y['drop'],ftc_gain=x.gain,control_gain=y.gain,param_harm=y.harm,saved_nll=y.avoided_nll/y.requests,forgone=(y.gain-x.gain),gross_saved=y['drop']-x['drop'],nll_ftc=x.nll,nll_control=y.nll))
 assert np.sum(np.abs(d.net-d.gross_saved+d.forgone))==0
 collect.append(d.reset_index())
 for p,l,r in [('full',1,360),('before',1,13),('active',14,360),('terminal',360,360)]:
  q=d.loc[l:r];a0=v[v.method.eq(cmp)&v.window.eq(p)].iloc[0]
  for field in ['net','fixed','requests']:assert q[field].sum()==a0[field]
  cnt=dict(window=p,vs=cmp,more=(q.net>0).sum(),equal=(q.net==0).sum(),fewer=(q.net<0).sum(),net=q.net.sum(),min_net=q.net.min(),max_net=q.net.max(),total=q.requests.sum())
  counts.append(cnt)
export('task_by_round',pd.concat(collect));export('task_round_counts',pd.DataFrame(counts))
if '--interim'in sys.argv:print('Interim counts checked.');raise SystemExit
assert len(trace)==540*4*10
key=['window','method']
observed=v.set_index(key).requests.sort_index()
expected=trace.groupby(key).requests.sum().sort_index()
assert observed.index.equals(expected.index) and np.array_equal(observed.values,expected.values)

rng=np.random.default_rng(190360)
sd=np.eye(6)[np.array(list(itertools.product(range(6),repeat=6)))].mean(1)
boot_s=rng.multinomial(6,np.full(6,1/6),size=10000)/6
boot_p=rng.multinomial(15,np.full(15,1/15),size=10000)/15
mix=(boot_s[:,:,None]*boot_p[:,None,:]).reshape(10000,90)
rows=[];ir=[]
for period in win:
 sub=trace[trace.window.eq(period)].copy()
 sub['cost']=sub.fee.astype(float)
 need=['requests','exposure','dec','inc','drop','gain','net','added','fixed','avoided_nll','hits','ce','harm','positive','any_dec','cost','down_despite_param_gain']
 t=sub.groupby(['method','seed','panel'])[need].sum()
 state=t.loc['FedTwinCast']
 for cmp in ['Single','Local projection','Original']:
  ctr=t.loc[cmp]
  assert state.index.equals(ctr.index) and len(ctr)==90
  assert (state.hits-ctr.hits==ctr.net).all()
  assert (state.requests==ctr.requests).all() and (state.exposure==ctr.exposure).all()
  assert (state.requests.nunique()==state.exposure.nunique()==1)
  assert np.allclose(ctr.avoided_nll,ctr.ce-state.ce,atol=1.e-6,rtol=1.e-5)
  z=pd.DataFrame(dict(net=ctr.net,fixed=ctr.fixed,added=ctr.added,gross_saved=ctr['drop']-state['drop'],forgone=ctr.gain-state.gain,avoided_declines=ctr.dec-state.dec,
   avoided_harm=ctr.harm-state.harm,fewer_traces_down=ctr.any_dec-state.any_dec,saved_nll=ctr.avoided_nll))
  assert (z.net==z.fixed-z.added).all()and (z.net==z.gross_saved-z.forgone).all()
  n=ctr.requests.sum();count=ctr.exposure.sum()
  for k in z.columns:
   a=z[k].values
   total=a.sum();bs=90*sd@a.reshape(6,15).mean(1);bi=90*mix@a
   one=a.reshape(6,15).sum(0)
   lo,hi=np.percentile(bs,[2.5,97.5])
   l,h=np.percentile(bi,[2.5,97.5])
   rows.append(dict(window=period,vs=cmp,measure=k,total=total,seed_lo=lo,seed_hi=hi,dual_lo=l,dual_hi=h,requests=n,exposures=count,
    loo_min=(total-one).min(),loo_max=(total-one).max(),positive_panels=(one>0).sum(),negative_panels=(one<0).sum()))
  o=z.reset_index();o.insert(0,'window',period);o.insert(1,'vs',cmp);ir.append(o)
export('micro_uncertainty',pd.DataFrame(rows));export('micro_panel_seed',pd.concat(ir))
p=pd.read_csv(out/'single_harm.csv',dtype={k:'int64' for k in ['t','client','queries','changed','fixed','added','ftc_single','single_orig','ftc_orig']}|{'avoided_nll':float})
by_case=trace[(trace.method=='Single')&(trace.window=='active')].groupby(['model','task']).harm.sum()
assert len(p)==by_case.sum()
assert (p.t>=14).all() and not p.duplicated(['model','task','seed','panel','client','t']).any()
p['improve']=p.ftc_single>0;p['decline']=p.ftc_single<0
p['identical']=p.changed.eq(0);p['same_count']=p.ftc_single.eq(0)
p['drop_single']=p.single_orig<0;p['drop_ftc']=p.ftc_orig<0
p['events']=1
fields=['events','queries','changed','identical','fixed','added','ftc_single','improve','decline','same_count','drop_single','drop_ftc','avoided_nll']
d=p.groupby(['model','task'])[fields].sum().reindex(by_case.index,fill_value=0)
assert np.array_equal(d.events.to_numpy(),by_case.to_numpy())
d=d.reset_index()
assert d.events.sum()==d['same_count'].sum()+d.improve.sum()+d.decline.sum()
export('single_harm_bycase',d)
print('360 rounds. Counts, costs and weighted contrasts verified.')
print(pd.DataFrame(rows).query("window=='full' and measure=='net'").round(3).to_string(index=False))
