if not __debug__:raise SystemExit('Run with assertions enabled')
import hashlib, itertools, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
if not __debug__:raise SystemExit('Do not use python -O for verification.')
base=Path(__file__).resolve().parents[1]
summary=base/'tables'
def table(name):
    f=summary/(name+'.csv')
    if not f.exists():f=summary/(name+'.csv.gz')
    return pd.read_csv(f)
def match(x,y):
    np.testing.assert_allclose(np.asarray(x),np.asarray(y),rtol=2e-8,atol=1.e-7,equal_nan=True)
def repeated(keys,df,nrows):
    assert not df.duplicated(keys).any() and len(df)==nrows
def main():
    sums=base.parent/'SHA256SUMS.txt'
    if sums.is_file():
        n=0
        for line in sums.read_text('utf-8').splitlines():
            hx,name=line.split('  ',1)
            f=(base.parent/name).resolve()
            assert f.is_relative_to(base.parent) and f.is_file(),name
            assert hashlib.sha256(f.read_bytes()).hexdigest()==hx,name
            n+=1
        print('Verified manifest entries:',n)
    p=table('table4_by_packet_log')
    repeated(['task','seed','panel','version','method'],p,25920)
    assert (p.iteration==p.version*5).all()
    assert p.groupby(['task','version','method']).size().eq(36).all()
    match(p.accuracy,p.correct/p.queries*100.)
    a=table('table4_protocol')
    repeated(['panel','version'],a,144)
    assert a.version.min()==1 and a.version.max()==24
    assert (a.total==a.down+a.terminal+a.fixed+a.payload).all()
    assert (a.payload==a.history+a.group+a.prepaid+a.bitmaps).all()
    assert (a.total<=9584).all() and (a.down==8432).all()
    z=table('table4_by_release').set_index(['task','method','version']).sort_index()
    v=p.groupby(['task','method','version'])
    assert v.size().index.equals(z.index)
    match(z.release_B,v.release_B.mean())
    match(z.average_B_24,v.average_B_24.mean())
    match(z.correct,v.correct.sum());match(z.support,v.queries.sum())
    match(z.accuracy,100*z.correct/z.support)
    b=p[p.method.isin(['fedtwincast','singleton'])].merge(a[['panel','version','total']],on=['panel','version'],validate='many_to_one')
    match(b.release_B,b.total)
    point=table('short_overall')
    periods={'before':(1,13),'active':(14,24),'terminal':(24,24),'all':(1,24)}
    seed_draws=np.array(list(itertools.product(range(6),repeat=6)))
    for tag,(lb,ub) in periods.items():
        index=p[p.version.between(lb,ub)].groupby(['seed','method']).correct.sum().unstack()
        for arm in ['singleton','local_projection','baseline']:
            q=point[(point.window==tag)&(point.vs==arm)&(point.outcome=='correct')].iloc[0]
            delta=(index.fedtwincast-index[arm]).values
            match(q.net,delta.sum())
            match([q.lo,q.hi],np.percentile(delta[seed_draws].sum(1),[2.5,97.5]))
    print('24-broadcast study:',len(p),'records, mean B',round(a.total.mean(),3))
    cfg=table('capacity_summary')
    f=cfg[cfg.scope.eq('fixed budget')].set_index('n')
    for n in f.index:
        minimum=8432+41*n+40+(10*n+7)//8
        assert f.loc[n,'raw_min_B']==minimum
        assert bool(f.loc[n,'feasible_frame'])==(minimum<=9584)
    c=table('capacity_by_request')
    c=c[(c.n==24)&(c.payload==128)]
    repeated(['panel','tau'],c,5385)
    assert c.verified.eq(1).all() and c.online.eq(1).all()
    q=table('traffic_360').sort_values('panel')
    assert len(q)==15 and q.tau.eq(12).all()
    assert q.prepaid.eq(0).all() and q.peak_total.le(9584).all()
    k=table('wire_per_release')
    assert np.array_equal(k.t.values,np.arange(1,361))
    match(k.mean_B.sum(),q.cumulative.mean());match(k.max_B.max(),q.peak_total.max())
    match(k.cumulative,k.mean_B.cumsum())
    assert k[k.t>=14].mean_B.eq(9486).all()
    print('Communication: 24 clients,',len(c),'switches,',c.no_prepay.sum(),'without advance bytes.')
    for name,n in [('server',78),('receiver',1872)]:
        x=table(name+'_cells')
        if name=='server':x=x[(x.n==24)&(x['mode']=='solo')]
        y=table(name+'_summary')
        assert len(x)==n
        for lab in ['ftc_ms','single_ms','local_ms','extra_single_ms','extra_local_ms']:
            q1=y[y.measure==lab].iloc[0]
            match([q1.p05,q1.p50,q1.p95],np.percentile(x[lab],[5,50,95]))
        for m in ('single','local'):match(x['extra_'+m+'_ms'],x.ftc_ms-x[m+'_ms'])
    if '--short' in sys.argv:return
    spec=json.loads((base/'code/protocol.json').read_bytes())
    d=table('trace_windows')
    key=['model','task','seed','panel']
    repeated(key+['method','window'],d,21600)
    assert d.groupby(key+['window']).size().eq(4).all()
    assert set(d.method)==set(spec['methods'])
    assert set(d.seed)==set(spec['seeds']) and set(d.panel)==set(range(15))
    assert (d.exposure==24*d.versions).all() and (d.versions==d['last']-d['first']+1).all()
    match(d.requests,d.versions*d.task.map(dict(banking=3080,clinc=4500,massive=2883)))
    match(d.net,d.fixed-d.added);match(d.net,d.direct_gain-d.direct_loss)
    match(d.hits+d.error_requests,d.requests)
    match(d.gain-d['drop'],d.corrected-d.introduced)
    additive=['exposure','requests','hits','ce','dec','inc','gain','drop','fee','fixed','added','harm','positive','net']
    overall=table('long_total').set_index(['window','method']).sort_index()
    runs=d.groupby(['window','method'])[additive].sum().sort_index()
    match(overall[additive],runs)
    secs=d[d.window.isin(['before','active'])].groupby(key+['method'])[additive].sum()
    windows=d[d.window.isin(['p1','p2','p3','p4','p5','p6'])].groupby(key+['method'])[additive].sum()
    full=d[d.window=='full'].set_index(key+['method']).sort_index()
    match(full[additive],secs);match(full[additive],windows)
    costs=full.reset_index().pivot(index=key,columns='method',values='fee')
    match(costs.Single,costs.FedTwinCast)
    match(costs.Single,costs.index.get_level_values('panel').map(q.set_index('panel').cumulative))
    match(costs['Local projection'],8432*360)
    arm='FedTwinCast'
    counts=table('task_by_round')
    repeated(['t','vs'],counts,1080)
    link=table('wire_groups')
    se=table('micro_uncertainty')
    w=table('effects')
    macro=table('paired_runs')
    for tag,lo,hi in [('full',1,360),('active',14,360),('before',1,13),('terminal',360,360)]:
        data=d[d.window==tag]
        blocks=data.pivot(index=key,columns='method',values='hits')
        ft=overall.loc[(tag,arm)]
        per_round=full.xs(arm,level="method").requests.sum()//spec["rounds"]
        assert ft.requests==(hi-lo+1)*per_round and ft.harm==0
        for vs in ['Single','Local projection','Original']:
            control=overall.loc[(tag,vs)]
            b=counts[counts.vs.eq(vs)&counts.t.between(lo,hi)]
            z=(blocks[arm]-blocks[vs])
            match(z,data[data.method.eq(vs)].set_index(key).sort_index().net)
            assert int(z.sum())==control.net==b.net.sum()==ft.hits-control.hits
            assert control.net==control['drop']-ft['drop']-control.gain+ft.gain
            assert control.dec-ft.dec==control.from_down-control.to_down
            piece=z.groupby('seed').sum().values
            seed=z.groupby('seed').size().values
            assert (seed==90).all()
            i=se[(se.window==tag)&(se.vs==vs)&(se.measure=='net')].iloc[0]
            match([i.seed_lo,i.seed_hi],np.percentile(piece[seed_draws].sum(1),[2.5,97.5]))
            mm=macro[(macro.window==tag)&(macro.vs==vs)]
            row=w[(w.window==tag)&(w.vs==vs)&(w.model=='all')&(w.outcome=='acc_pp')].iloc[0]
            match(row.estimate,mm.acc_pp.mean())
            match([row.lo,row.hi],np.percentile(mm.groupby('seed').acc_pp.mean().values[seed_draws].mean(1),[2.5,97.5]))
            gg=link[(link.window==tag)&(link.vs==vs)]
            if len(gg):
                assert len(gg)==4 and gg.net.sum()==control.net and gg.requests.sum()==ft.requests
            if tag=='full':print(arm,'vs',vs,'fixed, new, net:',*(int(control[k])for k in ('fixed','added','net')),'/ paired queries:',int(ft.requests))
    unsafe=table('single_harm')
    repeated(key+['client','t'],unsafe,int(overall.loc[('active','Single'),'harm']))
    expected=d[(d.method=='Single')&(d.window=='active')].set_index(key).harm
    observed=unsafe.groupby(key).size().reindex(expected.index,fill_value=0)
    assert np.array_equal(observed.to_numpy(),expected.to_numpy())
    if not unsafe.empty:
        assert unsafe.t.between(14,360).all() and unsafe.client.between(0,23).all()
        assert (unsafe.ftc_single==unsafe.fixed-unsafe.added).all() and (unsafe.inc>0).all()
        assert (unsafe.single_orig+unsafe.ftc_single==unsafe.ftc_orig).all()
    proofs=table('replay_receipts')
    repeated(key,proofs,540)
    per_run=proofs.set_index(key).sort_index()
    ref=full.xs(arm,level="method").sort_index()
    assert per_run.index.equals(ref.index)
    match(per_run.replays,ref.requests)
    match(per_run.replays,per_run.n*spec["rounds"])
    assert proofs.reverse_calls.between(0,spec["rounds"]).all()
    for fields in proofs.itertuples():
        if not fields.reverse_calls:assert pd.isna(fields.reverse_rounds)
        else:
            rounds=[int(float(x))for x in str(fields.reverse_rounds).split()]
            assert all(14<=j<=360 for j in rounds)and len(rounds)==fields.reverse_calls and len(set(rounds))==len(rounds)
    tg=table('long_trajectories')
    repeated(key+['method','window'],tg,540*4*4)
    retro=tg[tg.method==arm].set_index(key+['window']).sort_index()
    legacy=retro.xs('active60',level='window')
    assert legacy.tests.eq(60).all()
    assert retro.xs('every6',level='window').tests.eq(60).all()
    assert retro.xs('archive65',level='window').tests.eq(65).all()
    match(legacy.ever_down,retro.xs('archive65',level='window').ever_down)
    match(retro.xs('all',level='window').ever_down,full.xs(arm,level='method').any_dec)
    for method,field in zip(spec['methods'],('original','single','ftc','local')):
        a1=proofs.set_index(key).sort_index()[field+'_hits']
        a2=full.xs(method,level='method').sort_index().hits
        assert a1.index.equals(a2.index)
        match(a1,a2)
    for sz in spec['models']:
        name=base/'evidence/completion'/f'portable_{sz}.json'
        if name.is_file():
            confirm=json.loads(name.read_bytes())
            row=proofs[(proofs.model==sz)&(proofs.task=='banking')&(proofs.seed==62001)&(proofs.panel==0)].iloc[0]
            for k,l in [('loss','metric'),('ce','ce'),('eq','same'),('pred','predict')]:assert confirm['equal_sha256'][k]==row[l]
            assert row.local_wire==confirm['wirelp']
    tail=table('severity_summary')
    curve=table('severity_curve')
    rx=table('outage_summary')
    detail=table('receiver_pairs')
    recovery=table('recovery_summary')
    for method in ('Single',arm,'Local projection'):
        for window in ('active','full'):
            target=overall.loc[(window,method)]
            for side in ('gain','loss'):
                u=tail[(tail.method==method)&(tail.window==window)&(tail.side==side)].iloc[0]
                h=curve[(curve.method==method)&(curve.window==window)&(curve.side==side)].sort_values('threshold_pp')
                assert len(h)==401 and h.above.iloc[-1]==0 and h.above.is_monotonic_decreasing
                assert h.above.iloc[0]==u.events==target['inc' if side=='gain'else'dec']
                assert u.sum_answers==target['gain'if side=='gain'else'drop']
                if side=='loss':
                    assert u.over1==h.above.iloc[4]==target.dec1
                    match(u.max_pp,target.max_drop)
            if method==arm:continue
            rec=detail[detail.vs.eq(method)]
            if window=='active':rec=rec[rec.window=='active']
            assert rec.net.sum()==target.net and rec.requests.sum()==target.requests
            for scope in ('all','nonempty'):
                x=rx[(rx.vs==method)&(rx.window==window)&(rx.scope==scope)]
                z=recovery[(recovery.vs==method)&(recovery.window==window)&(recovery.factor=='prior')&(recovery.scope==scope)]
                assert x.net.sum()==z.net.sum()==target.net
                assert x.fixed.sum()==target.fixed and x.added.sum()==target.added
                assert x.ftc_dec.sum()==overall.loc[(window,arm),'dec'] and x.control_dec.sum()==target.dec
                if scope=='all':assert x.requests.sum()==target.requests
                match(x.pm,x.net*1e6/x.requests)
    stages=table('reception_raw')
    repeated(key+['gap'],stages,2160)
    returns=table('reception_loss')
    repeated(['model','task','gap','vs'],returns,108)
    levels=stages.groupby(key).sum(numeric_only=True)
    for method,tag in zip(spec['methods'],('orig','single','ftc','local')):
        arm_rows=d[(d.method==method)&(d.window=='active')].set_index(key).sort_index()
        assert levels.index.equals(arm_rows.index)
        match(levels[tag+'_hits'],arm_rows.hits)
        match(levels[tag+'_ce'],arm_rows.ce)
        match(levels.requests,arm_rows.requests)
    for row in returns.itertuples():
        sel=stages
        for k in ('model','task','gap'):
            v=getattr(row,k)
            if v not in ('all','active'):sel=sel[sel[k].eq(v)]
        sums_rec=sel.sum(numeric_only=True)
        name={'Single':'single','Original':'orig','Local projection':'local'}[row.vs]
        hits=sums_rec[name+'_hits']
        assert row.requests==sums_rec.requests and row.slots==sums_rec.slots
        assert row.net==sums_rec.ftc_hits-hits==row.ftc_orig-row.other_orig
        assert row.ftc_orig==sums_rec.ftc_hits-sums_rec.orig_hits
        match(row.ftc_ce,sums_rec.ftc_ce/row.requests)
        match(row.other_ce,sums_rec[name+'_ce']/row.requests)
        match(row.orig_ce,sums_rec.orig_ce/row.requests)
        match(row.ce_reduction,row.other_ce-row.ftc_ce)
        match(row.per_million,1e6*row.net/row.requests)
        if row.gap=='3+'and row.vs=='Local projection'and row.model=='all':
            assert row.requests>0
            print('First reception after 3+ empty bursts:',row.net,'net errors avoided vs. Local projection.')
    print('Paired release counts, intervals, costs and timings verified.')
if __name__=='__main__':main()
