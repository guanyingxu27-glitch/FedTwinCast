if not __debug__:raise SystemExit('Run with assertions enabled')
import numpy as np
import pandas as pd
import json,hashlib
from pathlib import Path
base=Path(__file__).resolve().parents[1]
cfg=json.loads((base/'code/protocol.json').read_bytes())
run=base/'evidence'/'results'
table=base/'tables'
mask=base/'evidence/masks360.npz'
assert hashlib.sha256(mask.read_bytes()).hexdigest()==cfg['masks']
with np.load(mask)as f:got=f['observed'].any(-1).transpose(0,2,1)
assert got.shape==(15,360,24)
def expected(view,k,count):
    a=view[k].to_numpy()
    if k=='ce':
        np.testing.assert_allclose(a,count,rtol=1.e-9,atol=1.e-7)
    else:np.testing.assert_array_equal(a,count)

cases=got.copy()
for offset in [1,2,3]:
    cases[:,offset:] &= ~got[:,:-offset]
cases[:,:13]=False
overall=[]
parts=len(cfg['models'])*len(cfg['tasks'])*len(cfg['seeds'])
assert parts==36
for f in sorted(run.glob('*/*/s*_p??.npz')):
    rec=json.loads(f.with_suffix('.json').read_bytes())
    idx=rec['panel']
    assert rec['mode']=='archive_checked'
    assert rec['sha']==hashlib.sha256(f.read_bytes()).hexdigest()
    with np.load(f)as data:
        who=data['who']
        order=who.argsort(kind='stable')
        cut=np.flatnonzero(np.r_[True,np.diff(who[order])!=0])
        assert len(cut)==24 and np.array_equal(who[order][cut],np.arange(24))
        pred=data['pred']
        truth=data['y']
        metric=data['loss']
        cross=data['ce']
        assert np.isfinite(cross).all() and np.isfinite(metric).all()
        assert np.array_equal(pred[:13,:3],np.broadcast_to(pred[:13,0:1],pred[:13,:3].shape))
        isright=pred==truth
        correct=np.add.reduceat(isright[:,:,order],cut,axis=2,dtype=np.int64)
        same=(~got[idx])[:,who]
        assert np.all((pred[:,2]==pred[:,3])[same])
        assert np.all((pred[:,2]==pred[:,1])[same])
        bad=metric[:,1]>metric[:,0]
        fix=(~isright)&isright[:,2:3]
        new=isright&(~isright[:,2:3])
        for start,win in ((0,'full'),(13,'active')):
            r=correct[start:]
            m=metric[start:]
            c=cross[start:]
            ragged=r-r[:,0:1]
            axis=(0,2)
            out=dict(hits=r.sum(axis),fixed=fix[start:].sum(axis),added=new[start:].sum(axis),
                harm=(m>m[:,:1]).sum(axis),positive=(m<m[:,:1]).sum(axis),
                dec=(ragged<0).sum(axis),inc=(ragged>0).sum(axis),gain=np.maximum(ragged,0).sum(axis),
                drop=np.maximum(-ragged,0).sum(axis),ce=c.sum(axis),any_dec=(ragged<0).any(0).sum(1),
                any_inc=(ragged>0).any(0).sum(1),recover=(r*cases[idx,start:,None,:]).sum(axis),
                bad_up=((r>r[:,2:3])&bad[start:,None,:]).sum(axis),
                bad_down=((r<r[:,2:3])&bad[start:,None,:]).sum(axis))
            z=pd.DataFrame(out);z['method']=cfg['methods'];z['window']=win;overall.append(z)
assert len(overall)==1080
d=pd.concat(overall,ignore_index=True)
trace=pd.read_csv(table/'long_total.csv')
trouble=pd.read_csv(table/'single_harm.csv')
p=pd.read_csv(table/'outage_summary.csv',dtype={'prior':str})
for tag,x in d.groupby('window'):
    sums=x.groupby('method').sum(numeric_only=True)
    view=trace[trace.window==tag].set_index('method').loc[sums.index]
    for k in [nm for nm in sums if nm not in ('bad_up','bad_down','recover')]:expected(view,k,sums[k].values)
    check=sums.loc['Single']
    assert (trouble.ftc_single>0).sum()==check.bad_down
    assert (trouble.ftc_single<0).sum()==check.bad_up
    for arm in ['Single','Local projection']:
        row=p[(p.vs==arm)&(p.prior=='3+')&(p.window=='active')&(p.scope=='nonempty')].iloc[0]
        assert sums.loc['FedTwinCast','recover']-sums.loc[arm,'recover']==row.net
        assert sums.loc['FedTwinCast','recover']-sums.loc['Original','recover']==row.ftc_gain-row.ftc_drop
        assert sums.loc[arm,'recover']-sums.loc['Original','recover']==row.control_gain-row.control_drop
    print(tag,'Predictions and per-client aggregates agree.',sums[['hits','fixed','added','harm','recover']].to_string())
