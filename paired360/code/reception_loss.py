if not __debug__:raise SystemExit('Run with assertions enabled')
from pathlib import Path
import numpy as np, pandas as pd
import hashlib,json,sys
base=Path(__file__).resolve().parents[1]
tables=base/'tables'
cfg=json.loads((base/'code/protocol.json').read_bytes())
seeds=cfg['seeds'];methods=cfg['methods']
og,sg,ft,lp=methods
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
file=base/'evidence/masks360.npz'
assert sha(file)==cfg['masks']
with np.load(file)as mz:m=mz['observed'].sum(-1).transpose(0,2,1)
assert m.shape==(15,360,24)

num=np.arange(1,361)[:,None]
last=np.maximum.accumulate(np.where(m>0,num,0),axis=1)
prev=np.roll(last,1,axis=1);prev[:,0]=0
prior=num-1-prev
kind=np.where(m==0,3,np.where(prior==0,0,np.where(prior<3,1,2)))
use=num>=14
records=[]
for file in sorted((base/'evidence/results').glob('*/*/s*_p??.npz')):
    info=json.loads(file.with_suffix('.json').read_bytes())
    model,task,seed,panel=[info[x]for x in ['size','task','seed','panel']]
    assert info['sha']==sha(file)
    with np.load(file)as f:
        ce=f['ce']
        who=f['who']
        pred=f['pred']==f['y']
    n=np.bincount(who)
    for j,gap in enumerate(['0','1-2','3+','empty']):
        slots=(kind[panel]==j)&use
        sel=slots[:,who]
        counts=int(n@slots.sum(0))
        assert counts==sel.sum()

        unroll=ce.transpose(0,2,1)[slots].sum(0)
        hits=pred.transpose(0,2,1)[sel].sum(0)
        if not counts:assert not np.any(unroll)
        if j==3:
            assert np.unique(hits).size==1
            assert np.max(np.abs(unroll-unroll[0]))<1.e-6
        row=dict(model=model,task=task,seed=seed,panel=panel,gap=gap,slots=int(slots.sum()),requests=counts)
        for i,k in enumerate(('orig','single','ftc','local')):
            row[k+'_hits']=int(hits[i]);row[k+'_ce']=float(unroll[i])
        records.append(row)
raw=pd.DataFrame(records)
keys=['model','task','seed','panel']
cols=['requests','slots','orig_hits','single_hits','ftc_hits','local_hits','orig_ce','single_ce','ftc_ce','local_ce']
assert len(raw)==2160 and not raw.duplicated(keys+['gap']).any()
runs=raw.groupby(keys)[cols].sum()
prev=pd.read_csv(tables/'trace_windows.csv.gz')
for method,key in zip(methods,['orig','single','ftc','local']):
    g=prev[prev.window.eq('active')&prev.method.eq(method)].set_index(keys).sort_index()
    assert g.index.equals(runs.index)
    np.testing.assert_array_equal(g.requests,runs.requests)
    np.testing.assert_array_equal(g.hits,runs[key+'_hits'])
    np.testing.assert_allclose(g.ce,runs[key+'_ce'],rtol=1e-9)
ix=pd.MultiIndex.from_product([seeds,range(15)],names=['seed','panel'])
rng=np.random.default_rng(190360)
s=rng.multinomial(6,np.full(6,1/6),size=10000)/6
p=rng.multinomial(15,np.full(15,1/15),size=10000)/15
draw=(s[:,:,None]*p[:,None,:]).reshape(-1,90)
result=[]
def collapse(b,model,task,gap):
    v=b.groupby(['seed','panel'])[cols].sum().reindex(ix,fill_value=0)
    assert not v.isna().to_numpy().any()
    r=v.sum()
    for method,key in [(sg,'single'),(lp,'local'),(og,'orig')]:
        avoid=v.ftc_hits-v[key+'_hits']
        dce=v[key+'_ce']-v.ftc_ce
        t=pd.DataFrame(dict(n=v.requests,net=avoid,delta=dce)).to_numpy()
        z=draw@t
        take=z[z[:,0]>0]
        row=dict(model=model,task=task,gap=gap,vs=method,valid=len(take),
            slots=int(r.slots),requests=int(r.requests),net=int(avoid.sum()),saved_ce=dce.sum(),
            ftc_orig=int(r.ftc_hits-r.orig_hits),other_orig=int(r[key+'_hits']-r.orig_hits),
            ftc_ce=r.ftc_ce/r.requests,other_ce=r[key+'_ce']/r.requests,orig_ce=r.orig_ce/r.requests)
        for j,n,scale in [(1,'per_million',1e6),(2,'ce_reduction',1)]:
            Q=scale*t[:,j].sum()/r.requests
            lo,hi=np.percentile(scale*take[:,j]/take[:,0],[2.5,97.5])
            row.update({n:Q,n+'_lo':lo,n+'_hi':hi})
        result.append(row)
for name in ['0','1-2','3+','active']:
    g=raw if name=='active'else raw[raw.gap==name]
    for (sz,t),d in g.groupby(['model','task']):collapse(d,sz,t,name)
    for sz,d in g.groupby('model'):collapse(d,sz,'all',name)
    collapse(g,'all','all',name)
out=pd.DataFrame(result)
checks=pd.read_csv(tables/'outage_summary.csv',dtype={'prior':str})
for r in checks[(checks.scope=='nonempty')&(checks.window=='active')].itertuples(index=False):
    y=out[(out.model=='all')&(out.gap==r.prior)&(out.vs==r.vs)].iloc[0]
    assert y.requests==r.requests and y.net==r.net
    np.testing.assert_allclose([y.per_million_lo,y.per_million_hi],[r.joint_lo,r.joint_hi],rtol=1e-9,atol=1e-9)
raw.to_csv(tables/'reception_raw.csv.gz',index=False,float_format='%.17g',compression={'method':'gzip','mtime':0})
out.to_csv(tables/'reception_loss.csv',index=False,float_format='%.15g')
print(out[(out.gap=='3+')&(out.vs==lp)][['model','task','net','ftc_orig','other_orig','ce_reduction']].to_string(index=False))
