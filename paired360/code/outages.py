if not __debug__:raise SystemExit('Run with assertions enabled')
from pathlib import Path
import itertools
import numpy as np,pandas as pd
t=Path(__file__).resolve().parents[1]/'tables'
d=pd.read_csv(t/'recovery_by_cell.csv.gz',dtype={'prior':str})
assert d.panel.nunique()==15 and d.seed.nunique()==6
ix=pd.MultiIndex.from_product([range(62001,62007),range(15)],names=['seed','panel'])
rng=np.random.default_rng(190360)
seeds=np.eye(6)[np.array(list(itertools.product(np.arange(6),repeat=6)))].mean(1)
a=rng.multinomial(6,np.full(6,1/6),10000)/6
b=rng.multinomial(15,np.full(15,1/15),10000)/15
joint=(a[:,:,None]*b[:,None,:]).reshape(10000,90)
metrics=['requests','net','fixed','added','ftc_dec','control_dec','ftc_drop','control_drop','ftc_gain','control_gain','exposures']
def pm(arr):
    return 1e6*arr[:,1]/arr[:,0]
def add(g,columns):
    u=g.groupby(['seed','panel'])[metrics].sum().reindex(ix,fill_value=0)
    r=u.to_numpy()
    h2=r.reshape(6,15,-1)
    t2=h2.sum(1)
    tot=u.sum(0)
    assert tot.requests>0 and tot.net==tot.fixed-tot.added
    assert tot.net==tot.ftc_gain-tot.control_gain+tot.control_drop-tot.ftc_drop
    seed=seeds@t2[:,:2]
    cm=joint@r[:,:2]
    panel=h2.sum(0)[:,:2]
    loo=panel.sum(0)-panel
    s,l,j=(y[y[:,0]>0] for y in (seed,loo,cm))
    assert len(s)==len(seeds) and len(l)==15 and len(j)>0
    lo,hi=np.percentile(pm(s),[2.5,97.5]);l2,h2=np.percentile(pm(j),[2.5,97.5])
    arr={**columns,**tot.astype(int).to_dict(), 'pm':1e6*tot.net/tot.requests,'lo':lo,'hi':hi,'joint_lo':l2,'joint_hi':h2,
        'valid_draws':len(j),'loo_lo':pm(l).min(),'loo_hi':pm(l).max(),'positive_seed':int(sum(t2[:,1]>0)),'negative_seed':int(sum(t2[:,1]<0)),
        'groups':int(sum(panel[:,0]>0)), 'positive_groups':int(sum(panel[:,1]>0)), 'negative_groups':int(sum(panel[:,1]<0))}
    return arr
rows=[];cases=[]
for arm,group in d.groupby('vs'):
    for win,x in [('full',group),('active',group[group.window=='active'])]:
        for scope,y in [('all',x),('nonempty',x[x.receipt!='none'])]:
            y=y.copy()
            for prior,g in y.groupby('prior'):
                keys=dict(vs=arm,window=win,scope=scope,prior=prior)
                rows.append(add(g,keys))
                for (model,task),gr in g.groupby(['model','task']):
                    v=gr[metrics].sum()
                    cases.append(dict(**keys,model=model,task=task,**v.to_dict(),pm=1e6*v.net/v.requests))
out=pd.DataFrame(rows);det=pd.DataFrame(cases)
lookup=pd.read_csv(t/'long_total.csv')
for (arm,win,tag),g in out.groupby(['vs','window','scope']):
    a=lookup[(lookup.method==arm)&(lookup.window==win)].iloc[0]
    assert len(g)==3 and g.net.sum()==a.net and g.fixed.sum()==a.fixed and g.added.sum()==a.added
    assert tag=='nonempty' or g.requests.sum()==a.requests
k=['vs','window','scope','prior']
assert np.array_equal(det.groupby(k).net.sum().sort_index(),out.set_index(k).net.sort_index())
out.to_csv(t/'outage_summary.csv',index=False,float_format='%.14g')
det.to_csv(t/'outage_cases.csv',index=False,float_format='%.14g')
print(out.query("vs=='Local projection' and scope=='nonempty' and window=='active'")[['prior','net','requests','pm','joint_lo','joint_hi','loo_lo','loo_hi']].round(3).to_string(index=False))
