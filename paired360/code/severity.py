if not __debug__:raise SystemExit('Run with assertions enabled')
from pathlib import Path
import sys,itertools
import numpy as np,pandas as pd
base=Path(__file__).resolve().parents[1]
pilot='--interim'in sys.argv
out=base/('work/diagnostics' if pilot else 'tables')
p=pd.read_csv(out/'trace_windows.csv.gz')
q=p[p.method.eq('Original')&p.window.eq('full')].sort_values(['model','task','seed','panel'])
assert pilot or len(q)==540
arms=['Single','FedTwinCast','Local projection']
with np.load(base/'evidence/masks360.npz')as z:
    got=z['observed'].sum(3,dtype=int).transpose(0,2,1)
gap=np.zeros_like(got)
for j in range(1,360):gap[:,j]=(gap[:,j-1]+1)*(got[:,j-1]==0)
def mean_upper(y,f):

    size=len(y)*f
    k=int(size)
    return (y[:k].sum()+(size-k)*y[k])/size
rows=[];threshold=np.arange(401)*.25
all_curves={}
for x in q.itertuples(index=False):
    with np.load(base/'work'/f'{x.model}_{x.task}_{x.seed}_{x.panel:02d}.npz')as z:
        h=z['hits'].astype('i4')
        n=z['n'].reshape(24).astype('i4')
    v=h[:,1:]-h[:,:1]
    assert v.shape==(360,3,24) and min(n)>0
    for name,start in [('full',0),('active',13)]:
        for k,method in enumerate(arms):
            for sign,side in [(-1,'loss'),(1,'gain')]:
                delta=np.maximum(v[start:,k]*sign,0)
                frac=100*delta/n
                a=frac.ravel()
                desc=np.sort(a)[::-1]
                count=len(a)-np.searchsorted(desc[::-1],threshold,side='right')
                u,j=np.unravel_index(a.argmax(),frac.shape)
                absolute=u+start
                assert count[0]==(delta>0).sum() and count[4]==(100*delta>n).sum()
                t=(name,method,side)
                if t not in all_curves:all_curves[t]=np.zeros_like(count)
                all_curves[t]+=count
                rows.append(dict(model=x.model,task=x.task,seed=x.seed,panel=x.panel,hardware=x.hardware,
                 window=name,method=method,side=side,exposures=len(a),events=count[0],over1=count[4],
                 sum_answers=delta.sum(),max_answers=int(delta[u,j]),mean_pp=a.mean(),max_pp=desc[0],
                 worst10=mean_upper(desc,.1),worst1=mean_upper(desc,.01),worst01=mean_upper(desc,.001),
                 t=int(absolute+1),client=int(j),support=n[j],received=got[x.panel,absolute,j],prior=gap[x.panel,absolute,j]))
d=pd.DataFrame(rows)
for side in ('loss','gain'):
    i=['model','task','seed','panel','window','method']
    B=d[d.side==side].set_index(i).sort_index()
    o=p[p.method.isin(arms)&p.window.isin(['full','active'])].set_index(i).sort_index()
    assert B.index.equals(o.index)
    assert (B.sum_answers==o['drop' if side=='loss' else 'gain']).all()
    assert (B.events==o['dec' if side=='loss' else 'inc']).all()
    if side=='loss':
        assert (B.over1==o.dec1).all()
        assert np.allclose(B.max_pp,o.max_drop)
    assert (B.worst01<=B.max_pp+1e-10).all() and (B.worst01>=B.worst1-1e-10).all()
    assert (B.worst1>=B.worst10-1e-10).all() and (B.worst10>=B.mean_pp-1e-10).all()
d.to_csv(out/'severity_runs.csv.gz',index=False,float_format='%.14g',compression={'method':'gzip','mtime':0})
totals=[]
for (period,method,side),freq in all_curves.items():
    assert np.all(np.diff(freq)<=0) and freq[-1]==0
    exposure=24*(360 if period=='full' else 347)*len(q)
    totals.extend((period,method,side,t,f,exposure)for t,f in zip(threshold,freq))
pd.DataFrame(totals,columns=['window','method','side','threshold_pp','above','exposures']).to_csv(out/'severity_curve.csv',index=False)
key=['window','method','side']
detail=d.groupby(key,as_index=False).agg(runs=('seed','size'),exposures=('exposures','sum'),events=('events','sum'),over1=('over1','sum'),
       sum_answers=('sum_answers','sum'),mean_pp=('mean_pp','mean'),max_pp=('max_pp','max'),mean_max_pp=('max_pp','mean'),worst10=('worst10','mean'),worst1=('worst1','mean'),worst01=('worst01','mean'))
detail.to_csv(out/'severity_summary.csv',index=False,float_format='%.14g')
print(detail[detail.window=='full'][['method','side','events','over1','max_pp','mean_max_pp','worst1','worst01']].round(5).to_string(index=False))
if pilot:raise SystemExit
rng=np.random.default_rng(62360)
W=np.eye(6)[np.asarray(list(itertools.product(range(6),repeat=6)))].mean(1)
ws=rng.multinomial(6,np.full(6,1/6),10000)/6
wp=rng.multinomial(15,np.full(15,1/15),10000)/15
mix=(ws[:,:,None]*wp[:,None,:]).reshape(10000,90)
cols=['mean_pp','worst10','worst1','worst01','max_pp']
pairs=[]
for (window,side),y in d.groupby(['window','side']):
    v=y.groupby(['method','seed','panel'])[cols].mean().sort_index()
    for vs in ['Single','Local projection']:
        diff=v.loc[vs]-v.loc['FedTwinCast']
        if side=='gain':diff=-diff
        b=diff.to_numpy().reshape(6,15,len(cols))
        cond=W@b.mean(1);joint=mix@diff.to_numpy()
        a1,a2=np.percentile(cond,[2.5,97.5],axis=0);b1,b2=np.percentile(joint,[2.5,97.5],axis=0)
        loo=(b.sum((0,1))-b.sum(0))/(6*14)
        for i,c in enumerate(cols):
            pairs.append(dict(window=window,side=side,vs=vs,measure=c,estimate=b[:,:,i].mean(),lo=a1[i],hi=a2[i],
             joint_lo=b1[i],joint_hi=b2[i],loo_lo=loo[:,i].min(),loo_hi=loo[:,i].max()))
pd.DataFrame(pairs).to_csv(out/'severity_intervals.csv',index=False,float_format='%.14g')
