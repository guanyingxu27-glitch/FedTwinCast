if not __debug__:raise SystemExit('Run with assertions enabled')
from pathlib import Path
import numpy as np,pandas as pd,sys
home=Path(__file__).resolve().parents[1]
test='--interim' in sys.argv
t=home/('work/diagnostics' if test else 'tables')
r=['lt25','25to50','50to75','ge75']
with np.load(home/'evidence/masks360.npz')as z:
    got=z['observed'].sum(3,dtype=int).transpose(0,2,1)
    assert got.shape==(15,360,24)
    previous=np.zeros_like(got)
    for j in range(1,360):previous[:,j]=(previous[:,j-1]+1)*(got[:,j-1]==0)
    band=np.minimum(3,(3600-got.sum(1))//900)
    gap=np.where(previous==0,0,np.where(previous>2,2,1))
    now=np.where(got==0,0,np.where(got==10,2,1))
    active=(np.arange(360)[None,:,None]>=13)
    group=((((active*4)+band[:,None,:])*3+gap)*3+now).reshape(15,-1)
labels=[]
for tag in ('before','active'):
    for severity in r:
        for time in ('0','1-2','3+'):
            for receipt in ('none','partial','all'):
                labels.append([tag,severity,time,receipt])
frame=pd.read_csv(t/'trace_windows.csv.gz')
cells=frame[frame.method.eq('Original') & frame.window.eq('full')].sort_values(['model','task','seed','panel'])
assert test or len(cells)==540
totals=[];vs=['Single','Local projection']
for x in cells.itertuples(index=False):
    p=home/'work'/f'{x.model}_{x.task}_{x.seed}_{x.panel:02d}.npz'
    with np.load(p) as z:
        hits=z['hits'].astype('i4')
        n=z['n'].astype('i4')
        fix=z['fix'];add=z['add']
    def roll(y):
        return np.bincount(group[x.panel],np.broadcast_to(y,(360,24)).ravel(),minlength=len(labels)).astype('i8')
    m=roll(1);q=roll(n.reshape(1,24))
    assert q.sum()==x.requests and m.sum()==x.exposure
    ids=np.flatnonzero(m)
    orig=hits[:,0];u=hits[:,2]
    for j,k in zip((1,3),vs):
        d=hits[:,j];delta=u-d
        assert (delta[got[x.panel]==0]==0).all()
        sel=np.column_stack([m,q,roll(delta),roll(fix[:,j]),roll(add[:,j]),roll(u<orig),roll(d<orig),roll(u>d),roll(d>u),
          roll(np.maximum(0,orig-u)),roll(np.maximum(0,orig-d)),roll(np.maximum(0,u-orig)),roll(np.maximum(0,d-orig))])
        for ix in ids:totals.append((x.model,x.task,x.seed,x.panel,x.hardware,k,*labels[ix],*sel[ix]))
keys='model task seed panel hardware vs window level prior receipt'.split()
measures='exposures requests net fixed added ftc_dec control_dec ftc_better ftc_worse ftc_drop control_drop ftc_gain control_gain'.split()
d=pd.DataFrame(totals,columns=keys+measures)
assert d.net.eq(d.fixed-d.added).all()
assert (d.net==d.ftc_gain-d.control_gain+d.control_drop-d.ftc_drop).all()
assert d[d.receipt=='none'][['net','fixed','added','ftc_dec','control_dec']].eq(0).all().all()
check=frame[(frame.method.isin(vs))&frame.window.isin(['before','active'])].set_index(['model','task','seed','panel','method','window']).sort_index()
out=d.groupby(['model','task','seed','panel','vs','window'])[measures].sum().sort_index()
for k in ['requests','net','fixed','added']:
    assert np.array_equal(out[k],check[k]),k
assert np.array_equal(out.control_dec,check.dec)
assert np.array_equal(out.control_drop,check['drop'])
d.to_csv(t/'recovery_by_cell.csv.gz',index=False,compression={'method':'gzip','mtime':0})
rows=[];jack=[]
for arm,a in d.groupby('vs'):
    for name,y in [('full',a),*list(a.groupby('window'))]:
        for variable in ['level','prior','receipt','hardware']:
            for cat,sub in y.groupby(variable):
                for scope in ('all','nonempty'):
                    g=sub if scope=='all' else sub[sub.receipt!='none']
                    if not len(g):continue
                    t1=g[measures].sum()
                    panels=g.groupby('panel')[measures].sum()
                    loo= t1 - panels
                    pm=1e6*loo.net/loo.requests.replace(0,np.nan)
                    desc=dict(vs=arm,window=name,factor=variable,category=cat,scope=scope)
                    rows.append(dict(**desc,**t1.to_dict(),pm=1e6*t1.net/t1.requests,panels=len(panels),
                     plus=int((panels.net>0).sum()),minus=int((panels.net<0).sum()),zero=int((panels.net==0).sum()),
                     lo=pm.min(),hi=pm.max(),min_net=loo.net.min(),max_net=loo.net.max()))
                    for j,v in panels.iterrows():
                        jack.append(dict(**desc,panel=int(j),panel_requests=int(v.requests),panel_net=int(v.net),
                          remaining_net=int(loo.net.loc[j]),remaining_requests=int(loo.requests.loc[j]),remaining_pm=pm.loc[j]))
summary=pd.DataFrame(rows)
summary.to_csv(t/'recovery_summary.csv',index=False,float_format='%.14g')
pd.DataFrame(jack).to_csv(t/'recovery_leave_panel_out.csv',index=False,float_format='%.14g')
v=summary.query("vs=='Local projection' and window=='full' and scope=='all' and factor=='level'")
print(v[['category','panels','pm','net','lo','hi']].round(3).to_string(index=False))
