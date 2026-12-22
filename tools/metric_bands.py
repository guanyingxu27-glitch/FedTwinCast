"""Paired uncertainty and recurring errors for all locked comparisons.

Read only after the base checkers finish. Label-wise error counts give
macro F1 in each bootstrap sample. Accuracy and F1 are percentage points.
Positive always favors the compressor. CE is comparator minus compressor.
No loss per request is available for the earlier (240-round) checkpoint,
so only seed-level intervals are reported for CE there.
"""
from pathlib import Path
import argparse, itertools
from strict_wins import data, save, closest, CELLS, NAMES
from verify import js,digest,seeds,SPEC,scores
import numpy as np
from scipy.sparse import csr_matrix

def index(root):
    paths = {}
    for d in ('paired','shared_range','packetshape','totalcap','half_sb','delta_transport',
              'narrow_cap','seed_delivery','fresh_seeds'):
        for p in (root / 'analysis' / d).rglob('*.npz'):
            if not ('held' in p.parts or d in ('seed_delivery','fresh_seeds')):
                continue
            r = p.with_suffix('.json')
            if r.exists():
                sig = js(r)['sha']
                paths.setdefault(sig,p)
    return paths

def reads(key,paths,table,groups):
    x,t,c,mode=key
    k=SPEC[t][0]
    sub=[r for r in table if (r['model'],r['task'])==(x,t)]
    group=closest(groups,dict(model=x,task=t))
    names=sorted(NAMES) if mode=='fixed' else sorted({r['method'] for r in sub}-{'shaped'})
    assert len(names)==int(group['peers'])
    first=62001 if c=='initial' else 62101
    assert len({int(r['seed']) for r in sub})==6
    preds=[];losses=[];stats=[];y=None
    for m in ['shaped']+names:
        pr=[];ce=[];sc=[]
        for sd in range(first,first+6):
            r=closest(sub,dict(method=m,seed=str(sd)))
            f=paths[r['sha']]
            assert digest(f)==r['sha']
            stop=int(r.get('round',360))
            with np.load(f,allow_pickle=False) as z:
                if y is None:y=z['ty'].astype(int)
                assert np.array_equal(y,z['ty'])
                if 'test_ticks' in z:tick=z['test_ticks']
                elif z['test'].ndim==2:tick=z['ticks']
                else:tick=np.asarray([int(z['ticks']) if 'ticks'in z and z['ticks'].ndim==0 else stop])
                j=np.flatnonzero(tick==stop).item()
                pr.append(z['tpred'].reshape(-1,len(y))[j])
                v=z['test'].reshape(-1,3)[j]*[100,100,1]
                assert np.allclose(v,[float(r[a]) for a in ('acc','f1','ce')],rtol=0,atol=1.e-9)
                sc.append(v)
                if mode!='tight':
                    a=z['tce'].reshape(-1,len(y))
                    assert len(a)==len(tick) or (len(a)==1 and j==len(tick)-1)
                    ce.append(a[j if len(a)>1 else 0].astype('f8'))
                    assert abs(ce[-1].mean()-v[2])<1.e-6
        preds.append(pr);losses.append(ce);stats.append(sc)
    stats=np.asarray(stats)
    stats[:,:,2]*=-1
    p=np.asarray(preds,dtype=int)
    check=np.stack(scores(y,p,k),axis=-1)*100.
    assert np.allclose(check,stats[:,:,:2],rtol=0,atol=1.e-10)
    for j,a in enumerate(('acc','f1','ce')):
        u=stats[:,:,j].mean(1)
        assert abs(u[0]-max(u[1:])-float(group[a+'_adv']))<1e-8
    return names,y,p,(-np.asarray(losses) if mode!='tight' else None),stats,group

def compressed(q,y,k):
    # rows are method by seed by class. Only incorrect requests add events.
    ix,id_req=np.where(q!=y[None,:])
    one=np.ones(len(ix),'f8')
    def make(l):
        return csr_matrix((one,(ix*k+l,id_req)),shape=(len(q)*k,len(y)))
    return make(y[id_req]),make(q[ix,id_req])

def joint(pred,y,loss,k):
    a,b,n=pred.shape
    rep=len(seeds)
    assert b==6 and rep==5000
    k0=2 if loss is None else 3
    out=np.zeros((a,rep,k0))
    wseed=np.eye(b)[seeds].sum(1)
    q=pred.reshape(a*b,n)
    negl,pos=compressed(q,y,k)
    base=csr_matrix((np.ones(n),(y,np.arange(n))),shape=(k,n))
    if loss is not None:loss=loss.reshape(-1,n)
    rng=np.random.default_rng(783916)
    for start in range(0,rep,100):
        cols=slice(start,start+100)
        h=100
        ids=rng.integers(n,size=(h,n))
        wt=np.bincount((ids+n*np.arange(h)[:,None]).ravel(),minlength=h*n).reshape(h,n)
        w=np.ascontiguousarray(wt.T,dtype='f8')
        real=(base@w)[None,:,:]
        miss=(negl@w).reshape(-1,k,h)
        spurious=(pos@w).reshape(-1,k,h)
        tp=real-miss
        covered=(real>0)
        assert np.all(spurious.sum(1)==miss.sum(1))
        denom=2*tp+miss+spurious
        f1=np.divide(2*tp,denom,out=np.zeros_like(tp),where=covered).sum(1)/covered.sum(1)
        acc=tp.sum(1)/n
        if start==0:
            left,right=scores(y[ids[0]],q[:,ids[0]],k)
            assert np.allclose(f1[:,0],right) and np.allclose(acc[:,0],left)
        sample=[acc*100.,f1*100.]
        if loss is not None:sample.append(loss@w/n)
        for j,v in enumerate(sample):
            out[:,cols,j]=np.einsum('msh,hs->mh',v.reshape(a,b,h),wseed[cols],optimize=True)/b
    return out[0]-out[1:].max(0)

def bounds(q):
    lo,hi=np.percentile(q,[2.5,97.5])
    # Report Bonferroni for 6 settings x 3 end points within one cohort and rule.
    blo,bhi=np.percentile(q,[2.5/18,100-2.5/18])
    return dict(lower=lo,upper=hi,adj_lower=blo,adj_upper=bhi)

def inspect(pair,key,out,patterns,exact):
    x,t,c,mode=key
    names,y,p,loss,stats,group=pair
    k=SPEC[t][0]
    rr=joint(p,y,loss,k)
    sc=np.einsum('msk,ds->mdk',stats,exact,optimize=True)/6
    sd=sc[0]-sc[1:].max(0)
    assert np.allclose([np.percentile(rr[:,0],w) for w in (2.5,97.5)],
                       [float(group[k]) for k in ('lower','upper')],atol=1e-9,rtol=0)
    head=dict(cohort=c,band=mode,model=x,task=t)
    for j,m in enumerate(('acc','f1','ce')):
        b=bounds(sd[:,j])
        a=bounds(rr[:,j]) if j<rr.shape[1] else dict.fromkeys(b,'')
        out.append(dict(**head,metric=m,peer=group[m+'_peer'],adv=float(group[m+'_adv']),
                        **a,**{'seed_'+k:v for k,v in b.items()}))
    i=names.index(group['acc_peer'])+1
    change=(p[0]==y).astype(int)-(p[i]==y).astype(int)
    net=change.sum(0)
    assert np.isclose(net.mean()/6*100,float(group['acc_adv']))
    n=[int((net==j).sum())for j in range(-6,7)]
    assert sum(n)==len(y)
    patterns.append(dict(**head,ref=names[i-1],requests=len(y),
                     better=int((change==1).sum()),worse=int((change==-1).sum()),
                     always_better=n[-1],always_worse=n[0],
                     distinct_improved=int((net>0).sum()),distinct_worsened=int((net<0).sum()),
                     sign_switch=int(((change.max(0)>0)&(change.min(0)<0)).sum()),
                     neutral=int((net==0).sum()),**{f'bin_{j+6}':v for j,v in zip(range(-6,7),n)}))
    print(x,t,c,mode,'%.3f'%float(group['acc_adv']), 'better/worse',patterns[-1]['better'],patterns[-1]['worse'],flush=True)

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('root',type=Path)
    cli.add_argument('--tables',type=Path,required=True)
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--cohorts',nargs='+',default=['initial','replicate'],choices=['initial','replicate'])
    cli.add_argument('--rules',nargs='+',default=['fixed','wide','tight'],choices=['fixed','wide','tight'])
    cli.add_argument('--strict',type=Path)
    a=cli.parse_args()
    assert __debug__
    d=a.tables
    env=data(a.strict or d,'strict_units')
    combinations=np.asarray(list(itertools.product(range(6),repeat=6)))
    exact=np.eye(6,dtype=float)[combinations].sum(1)
    assert exact.shape==(46656,6)
    paths=index(a.root)
    out=[];patterns=[]
    for c,mode in itertools.product(a.cohorts,a.rules):
        tab=data(d,('strong' if c=='initial' else 'fresh')+'_seeds' if mode=='fixed' else 'delivery_seeds')
        cond=lambda r:(r['band'],r['cohort'])==(mode,c)
        if mode!='fixed':tab=list(filter(cond,tab))
        groups=list(filter(cond,env))
        assert len(groups)==6
        for x,t in CELLS:
            key=x,t,c,mode
            inspect(reads(key,paths,tab,groups),key,out,patterns,exact)
    assert len(out)==3*len(patterns)==18*len(a.cohorts)*len(a.rules)
    save(a.output,'metric_intervals',out)
    save(a.output,'request_changes',patterns)

if __name__=='__main__':
    main()
