"""Offline arithmetic checks, independent of model code and GPU.
Pass a directory containing the review CSVs. No writes. No private inputs.
"""
from pathlib import Path
import argparse
if not __debug__:raise SystemExit("Enable assertions")
p=argparse.ArgumentParser()
p.add_argument('tables',type=Path)
p.add_argument('--partial',action='store_true',help='Check only the fixed-target, history and original results')
args=p.parse_args()
try:
 import numpy as np,pandas as pd
except ModuleNotFoundError as e: raise SystemExit("For the CPU-only verifier, install NumPy and pandas in your analysis environment. See REVIEW.md.") from e
def t(name):return pd.read_csv(args.tables/(name+'.csv'),encoding='utf-8-sig')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-10,atol=2e-8)
def expect(x):
 assert len(x)==1
 return x.iloc[0]
def dec():
 src=t('exact_sources')
 assert len(src)==36 and len(src.drop_duplicates(['model','task','seed']))==36
 assert (src.member_cases*1024==src.mask_checks).all()
 table=t('exact_detail');tot=t('exact_totals').set_index('method')
 assert len(table)==324 and len(tot)==9
 for k,w in table.groupby('method'):
  row=tot.loc[k]
  for c in ['tested','correct_pass','correct_reject','false_pass','false_reject']:eq(row[c],w[c].sum())
  eq(src.passes.sum(),row.correct_pass+row.false_reject)
  eq(row.tested,src.candidates.sum())
  eq(row.tested,row.correct_pass+row.false_reject+row.correct_reject+row.false_pass)
 assert tot.loc['fedtwincast',['false_pass','false_reject']].sum()==0
 z=t('opportunity_fraction').set_index('method')
 for k,w in z[z.helped>0].iterrows():eq(w.common_count_pct,100*w.both/w.helped)
 print("candidates, passes, logical mask cases:",*map(int,src[['candidates','passes','mask_checks']].sum()))
 print("improvement-count ratio, matched overlap (%)",100*z.loc['fedtwincast','helped']/z.loc['singleton','helped'],z.loc['singleton','common_count_pct'])
def paired():
 keys=['panel','model','task','method','seed','link']
 u=t('shared_devices').sort_values(keys+['acc','receiver']).reset_index(drop=True)
 assert len(u)==155520 and (u['size']>0).all() and not u.duplicated(keys+['receiver']).any()
 eq(u.acc,100*u.correct/u['size']);eq(u['difference'],u.correct-u.original)
 eq(u.correct-u.original,u.fix-u.broken)
 assert np.array_equal(u.decline,u.correct<u.original)
 assert not u.query("method=='fedtwincast'").worse_param.any()
 g=u.groupby(keys,sort=False)
 assert (g.receiver.nunique()==24).all()
 # Worst ten percent of 24 clients includes 40% of the third client.
 w=u.acc.to_numpy().reshape(-1,24)
 assert np.all(np.diff(w,axis=1)>=-1e-10)
 v=g.agg(n=('receiver','size'),less=('decline','sum'),more=('difference',lambda d:(d>0).sum()),
  client_acc=('acc','mean'),min_acc=('acc','min'),param_up=('worse_param','sum'),param_down=('reward','sum'))
 v['tail_acc']=(w[:,0]+w[:,1]+.4*w[:,2])/2.4
 o=t('shared_outcomes').set_index(keys)
 assert len(o)==len(v)==6480
 for col in v.columns:eq(v[col],o.loc[v.index,col])
 j=t('joint_endpoints').set_index(['panel','model','method'])
 for k,e in v.groupby(level=[0,1,3]):
  assert len(e)==108
  a=j.loc[k]
  for col in ['n','less','more','param_up','param_down']:eq(a[col],e[col].sum())
  for col in ['min_acc','client_acc','tail_acc']:eq(a[col],e[col].mean())
  if k[0]=='balanced' and k[-1]=='fedtwincast':print(k[1],"parameters improved/harmed; accuracy improved/harmed",*(int(a[c])for c in ['param_down','param_up','more','less']))
 u=t('gnb_devices')
 assert len(u)==12960 and (u.ftc<=u.original).all()
 v=t('channel_response').query("channel=='gnb' and scope=='all'")
 for q,s in u.groupby('model'):
  a=expect(v[v.model==q]);eq(a.ftc_down,s.fewer_ftc.sum());eq(a.local_down,s.fewer_ref.sum())
  eq(a.delta,100*(s.fewer_ftc.sum()-s.fewer_ref.sum())/len(s))
  print(q,"5G adverse cases FTC/local:",a.ftc_down,a.local_down)
def pairs_from_counts():
 # Recompute declines from integer counts and enumerate all ordered draws,
 # independently of the multinomial-weight implementation used in analysis.
 s=t("shared_devices")
 k=['model','task','seed','link','receiver']
 a=s[(s.panel=='balanced')&(s.method=='fedtwincast')].set_index(k).sort_index()
 b=s[(s.panel=='balanced')&(s.method=='local_projection')].set_index(k).sort_index()
 assert a.index.equals(b.index)and a.index.is_unique and len(a)==2*2592
 for label in ('size','original','ref_error'):eq(a[label],b[label])
 c=pd.DataFrame(dict(o=a.original,f=a.correct,l=b.correct,base=a.ref_error,ef=a.error,el=b.error),index=a.index).reset_index()
 z=t('gnb_devices')
 assert not z.duplicated(['model','task','seed','link','client']).any()
 assert z.n.min()>0
 cols={}
 for lab,col in [('o','original'),('f','ftc'),('l','local')]:
  n=z[col+'_acc']*z.n/100
  eq(n,np.rint(n));cols[lab]=np.rint(n).astype(int)
 eq((cols['f']<cols['o']).astype(int),z.fewer_ftc)
 eq((cols['l']<cols['o']).astype(int),z.fewer_ref)
 d=z[['model','seed','task','link']].assign(**cols,base=z.original,ef=z.ftc,el=z.local)
 summary=t('channel_response').set_index(['channel','model','scope'])
 assert len(summary)==8 and summary.index.is_unique
 idx=np.indices((6,)*6).reshape(6,-1).T
 assert idx.shape==(46656,6)
 for key,v in [('cell',c),('gnb',d)]:
  for q,x in v.groupby('model'):
   flags=(x.ef<x.base)&(x.el<x.base)
   for label,y in [('all',x),('both',x[flags])]:
    row=summary.loc[(key,q,label)]
    assert len(y)==row.n
    h=y.assign(df=(y.f<y.o).astype(int),dl=(y.l<y.o).astype(int),t=1)
    eq([row.ftc_down,row.local_down,row.ftc_up,row.local_up],[h.df.sum(),h.dl.sum(),(h.f>h.o).sum(),(h.l>h.o).sum()])
    g=h.groupby('seed')[['df','dl','t']].sum().to_numpy()
    assert g.shape==(6,3)
    fq,lp,n=g[idx].sum(axis=1).T
    assert np.all(n>0)
    p=np.sort(100*(fq-lp)/n)
    lim=p[np.ceil(np.array([.025,.975])*len(p)).astype(int)-1]
    eq(lim,[row.ci_low,row.ci_high])
    u=100*(h.df-h.dl)
    eq(row.delta,u.mean())
    for lab in ['link','task']:
     vals=[u[h[lab]!=j].mean()for j in h[lab].unique()]
     eq([row[lab+'_min'],row[lab+'_max']],[min(vals),max(vals)])
 print('8 paired rate contrasts, all 46,656 ordered six-seed resamples, link/task deletions: checked')
def extra_cost():
 b=t('boundary_cases');p=t('boundary_discrepancy')
 assert len(b)==270 and len(p)==6
 for (m,s),a in b.groupby(['model','stratum']):
  r=expect(p[(p.model==m)&(p.stratum==s)])
  assert len(a)==r.rays==45
  eq([r.pairs,r.mixed,r.positions],[a.pairs.sum(),a.mixed.sum(),a.steps.sum()])
  eq([r.bound_safe_max,r.bound_mean_max,r.direct_delta_abs],[a.abs_safe.max(),a.abs_mean.max(),a.max_abs_delta.max()])
  eq(a.legal_safe,a.legal_full);eq(a.legal_mean,a.legal_mean_full)
  assert not a[['sign_mismatch','mean_disagree']].to_numpy().any()
 e=t('cell_ledger')
 eq(e.full_sync,e.down+24*24*41+24*40+24*30)
 eq(e.full,e.down+e.receivers+e.fixed+e.payload)
 eq(e.extra_pct,100*(e.full/e.down-1))
 eq(e.payload_saved_pct,100*(1-e.payload/720))
 eq(e.total_saved_pct,100*(1-e.full/e.full_sync))
 eq(e.ack_wire,40+30+e.remainder)
 print('270 analytical vs direct boundary checks, 24-version cellular accounts: checked')
def service():
 a=t('service_all').query("family=='gnb'")
 assert len(a)==6900
 z=a[a.plain<=a.cap];assert len(z)==6210 and (z.feasible==1).all()
 assert (z.ack_payload<=z.cap).all() and (z.paid==z.dp).all()
 eq(z.ack_wire,z.ack_payload+40);eq(z.ack_payload,z['tail']+z.plain)
 eq(z.cum_system,z.cum_feedback+24*8432)
 eq(z.cum_feedback,z.cum_payload+(z.n*41+40)*24)
 c=t('cell_ledger')
 assert len(c)==6
 eq(c.down,24*8432);eq(c.payload,c.group+c.prepayment+c.remainder+c.new_bitmaps)
 eq(c.full,c.down+c.receivers+c.fixed+c.payload)
 eq(c.full_sync,c.down+c.receivers+c.fixed+24*30)
 print("one-ACK opportunities: no prepayment, prepayment, infeasible fresh bitmap",int(z.no_pre_ok.sum()),len(z),len(a)-len(z))
 print("increase vs original; saving vs all reports (%)",100*(c.full.mean()/c.down.mean()-1),100*(1-c.full.mean()/c.full_sync.mean()))
def cap():
 v=t('cap_ledger');tab=t('cap_envelope')
 assert len(v)==246 and len(tab)==90 and (v.total<=v.cap).all()
 eq(v.total,v.setup+v.up+v.down+v.ack)
 for k,g in v.groupby(['cohort','task','model']):
  u=g.set_index('method')
  r=u[~u.index.isin(['right','fedtwincast','low','shaped'])]
  assert len(r)==18 and u.cap.nunique()==1
  a=tab[(tab.cohort==k[0])&(tab.task==k[1])&(tab.model==k[2])]
  for q in a.itertuples():
   d=1 if q.metric!='ce' else -1
   eq(q.change,d*u.loc[q.method,q.metric]-(d*r[q.metric]).max())
 print('same-byte six-cell gains vs. best of 18, pp')
 print(tab.query("metric=='acc'").groupby(['cohort','method']).change.agg(['min','max','mean']).round(5).to_string())
def longitudinal():
 u=t('life_total')
 assert len(u)==4
 eq(u.n,u.ever_only_up+u.ever_only_down+u.ever_both+u.always_unchanged)
 eq(u.tested,u.n*60);eq(u.total_parameter,u.n*(360-13));eq(u.all_worse,0)
 a=expect(u[u.arm=='original'])
 print('ever better in parameter error / ever worse on accuracy / trajectories:',a.params_ever,a.accuracy_ever_down,a.n)
def windows():
 a=t('window_exposure');d=t('window_outcomes');g=t('window_scope')
 v=t('window_summary')
 assert len(a)==30 and len(d)==6480 and len(v)==60 and v.n.eq(2592).all()
 assert len(g)==300 and set(g.group)=={'all','any','some','complete','none'}
 eq(a.wire,a.payload+24*(8432+41*24+40))
 for n,u in a.groupby('link'):
  assert np.array_equal(u.deadline,[20,25,30,40,50]) and (np.diff(u.late)<=0).all()
 k=['model','deadline','method']
 y=d.groupby(k)[['less','more','param_up','param_down','n']].sum()
 for x in y:eq(y[x],v.set_index(k).loc[y.index,x])
 for x,z in [('accuracy_down','less'),('accuracy_up','more'),('parameter_better','param_down'),('parameter_worse','param_up')]:
  t0=g.pivot(columns='group',index=k,values=x)
  eq(t0['all'],y[z]);eq(t0['none'],0)
  eq(t0['any'],t0['complete']+t0['some']);eq(t0['all'],t0['any'])
 b=t('joint_endpoints').query("panel=='balanced'")
 sel=v[v.deadline==30].set_index(['model','method'])
 old=b.set_index(['model','method']).loc[sel.index]
 for f in ['less','more','tail_acc','n','param_up','param_down','mean_client_f1','min_acc']:
  eq(sel[f],old[f])
 sets=t('window_intersection')
 assert len(sets)==25920 and not sets.duplicated(['model','task','seed','link','deadline','device']).any()
 assert sets.correct.between(0,sets.n).all()
 assert np.array_equal(sets.scope.eq('neither'),sets.received.eq(0))
 assert np.array_equal(sets.scope.eq('both'),sets.changed_ftc.eq(1))
 assert np.array_equal(sets.received.gt(0),sets.changed_local.eq(1))
 group=['model','deadline']
 for method,suffix in [('fedtwincast','ftc'),('local_projection','local')]:
  outcome=sets['delta_'+suffix]
  assert (sets.correct+outcome).between(0,sets.n).all()
  assert not (outcome.ne(0) & sets['changed_'+suffix].eq(0)).any()
  eq(outcome.lt(0).astype(int),sets['dn_'+suffix])
  eq(outcome.gt(0).astype(int),sets['up_'+suffix])
  z=sets.groupby(group); u= v[v.method==method].set_index(group).sort_index()
  eq(z['dn_'+suffix].sum(),u.less);eq(z['up_'+suffix].sum(),u.more)
  eq(z['changed_'+suffix].sum(),u.param_down)
 mix=sets.groupby(group+['scope']); totals=t('window_mix').set_index(group+['scope']).sort_index()
 assert totals.index.equals(mix.size().index) and len(totals)==26 and totals.cases.sum()==25920
 eq(mix.size(),totals.cases)
 eq(totals.groupby(level=[0,1]).cases.sum(),2592)
 assert totals.index.get_level_values('scope').tolist().count('both')==10
 for field in ['dn_ftc','dn_local','up_ftc','up_local','delta_ftc','delta_local','changed_ftc','changed_local']:
  eq(mix[field].sum(),totals[field])
 eq(totals['diff'],totals.dn_ftc-totals.dn_local)
 print('task drop count differences by coverage',totals.groupby(level=2)['diff'].sum().to_dict())
 assert d.n.eq(24).all() and d.method.nunique()==6
 print("Five deadlines:",len(d),"24-client records across six methods,",len(sets),"paired client deliveries for FTC vs. local projection")
def final():
 for name,k in [('equal',3),('wider',7)]:
  u=t(name+'_seeds');v=t(name+'_validation')
  assert len(v)==720*k and len(u)==720
  assert not u.duplicated(['model','task','method','seed','head']).any()
  for key,a in v.groupby(['model','task','head','method']):
   q,d,h,m=key
   r=u[(u.model==q)&(u.task==d)&(u['head']==h)&(u.method==m)]
   assert len(r)==6 and r.lr_index.nunique()==1 and len(a)==k*6
   assert a.total.nunique()==1 and a['count'].between(0,a.total).all()
   assert (a.groupby('index').seed.nunique()==6).all()
   g=a.groupby('index')['count'].sum().sort_index()
   eq(r.validation_pct,100*g.max()/(a.total.iloc[0]*6))
   assert g.idxmax()==r.lr_index.iloc[0],(key,k,g.idxmax(),r.lr_index.iloc[0])
  print('verified validation choices',k,len(u))
 a=t('noack_audit');b=t('noack_checkpoints');c=t('noack_pairs')
 assert len(a)==108 and len(b)==108*66 and len(c)==216
 eq(a.wire-a.nominal,379164);eq(a.wire-a.noack_B,a.left)
 eq(a.more,12*(a.method!='fedtwincast').astype(int));eq(a.noack_B-a.nominal,a.more*29808)
 eq(b.diff_acc,100*(b.fix-b.loss)/b.n);eq(c.diff_acc,100*(c.fix-c.loss)/c.n)
 assert not b.loc[b.t<14,'argmax'].any()
 gaps=t('noack_parameters');third=t('noack_thirds')
 kk=['model','task','method','seed','t']
 assert len(gaps)==108*360 and not gaps.duplicated(kk).any()
 assert np.all(gaps.baseline>0)and np.array_equal(gaps.baseline>gaps.working,gaps.t>=14)
 eq(gaps.baseline-gaps.working,gaps.decrease)
 eq(gaps.relative_pct,100*gaps.decrease/gaps.baseline)
 r=b.loc[b.t>=14].merge(gaps,on=kk,validate='one_to_one')
 assert len(r)==6480
 for n,a0 in r.groupby((r.t-1)//120+1):
  row=expect(third[(third.method=='all')&(third.third==n)])
  assert len(a0)==2160
  for i,j in [('n','n'),('loss','broken'),('fix','correct'),('argmax','flips')]:eq(a0[i].sum(),row[j])
  eq(a0.decrease.median(),row.decrease)
 print('Reliable work-copy check: final relative decrease (median %) and changed predictions at round 360',gaps.loc[gaps.t==360,'relative_pct'].median(),r.loc[r.t==360,'argmax'].sum())
 x=t('elapsed_curves')
 assert len(x)==360*66 and (x.fit_s<x.elapsed_s).all()
 a=x.loc[x['round'].eq(360)].set_index(['model','task','seed','method'])
 assert len(a)==360 and a.index.is_unique
 f=a.xs('fedtwincast',level='method').sort_index()
 y=a.xs('right',level='method').sort_index()
 r=t('rate_crossover_pairs').set_index(['model','task','seed']).sort_index()
 assert len(r)==36 and r.index.equals(y.index)and r.index.equals(f.index)
 eq(f.up_B,y.up_B);eq(y.total_B-f.total_B,r.saved_total_B)
 eq(f.elapsed_s-y.elapsed_s,r.extra_s)
 assert r.extra_s.gt(0).all()and r.saved_total_B.gt(0).all()
 eq(r.equal_rate_Mbps,8e-6*r.saved_total_B/r.extra_s)
 eq(y.elapsed_s+8e-6*y.total_B/r.equal_rate_Mbps,f.elapsed_s+8e-6*f.total_B/r.equal_rate_Mbps)
 z=t('receiver_samples')
 assert len(z)==93312 and (z.time_ns>0).all() and z[['cache_diff','work_diff']].max().max()<1e-10
 print("execution, feedback fork and CPU records:",len(x),len(c),len(z))
def locked_seeds():
 from math import comb
 v=t("repeat_seeds");d=t('wider_seeds');u=t('repeat_primary_seeds')
 assert len(v)==720 and len(d)==720 and v.sha.nunique()==720
 assert set(v.seed)==set(range(62301,62307)) and set(d.seed)==set(range(62001,62007))
 key=['model','task','method','head']
 assert not v.duplicated(key+['seed']).any()
 val=d[key+['leader','rate']].drop_duplicates()
 assert len(val)==120 and len(val.merge(v,on=key+['leader','rate'],validate='one_to_many'))==720
 assert np.all(v.labels.str.len()==64)
 eq(100*v.correct/v.held_n,v.acc)
 c=t('repeat_checkpoints')
 assert len(c)==720*66 and set(c['round'])==set(t('locked_curves')['round'])
 e=c[c['round']==360].merge(v,on=key+['seed'],suffixes=('','_final'),validate='one_to_one')
 assert len(e)==720
 for x,y in [('accuracy','acc'),('ce','ce_final'),('f1','f1_final'),('total_B','wire_B')]:eq(e[x],e[y])
 selected=[]
 for k,r in v.groupby(['seed','model','task','head']):
  assert len(r)==10 and r.roster.nunique()==1 and r.leader.nunique()==1
  g=r.set_index('method')
  selected.append((*k,g.acc['shaped']-g.acc[r.leader.iloc[0]]))
 f=pd.DataFrame(selected,columns=['seed','model','task','head','delta'])
 a=f.groupby(['seed','head']).delta.mean().unstack(1)
 eq(a.single,u.single);eq(a.multi,u.multi);eq(a.multi-a.single,u.interaction)
 assert np.abs(u.interaction).min()>1e-8
 npos=int((u.interaction>0).sum());nneg=len(u)-npos
 q=expect(t('repeat_primary'));eq(q.interaction,u.interaction.mean())
 eq(q.sign_p,min(1,2*sum(comb(6,j)for j in range(min(npos,nneg)+1))/64))
 print('fixed seven-rate replication: 720 runs, 6 new training seeds, paired effect',q.interaction,'pp')
def counts(name,d):
 with np.load(args.tables/(name+'_class_counts.npz'),allow_pickle=False)as f:
  assert set(f.files)=={'true','guessed','correct'}
  a,b,c=(f[k]for k in ['true','guessed','correct'])
 assert a.shape==b.shape==c.shape==(len(d),150)
 assert all(x.dtype==np.uint16 for x in (a,b,c))
 assert np.all(c<=a) and np.all(c<=b) and a.sum(1).max()<=4500
 eq(a.sum(1),b.sum(1));eq(c.sum(1),d.correct)
 for label,k in [('banking',77),('massive',60),('clinc',150)]:
  rows=d.task.eq(label).to_numpy()
  for z in (a,b,c):assert not z[rows,k:].any()
 support=(a>0).sum(1);assert support.min()>0
 eq(support,d.classes)
 # If y has no examples of class j, true positives for j must be zero.
 fraction=np.divide(200.*c,np.maximum(1,a+b))
 f1=fraction.sum(1)/support
 acc=100.*c.sum(1)/a.sum(1)
 return acc,f1
def class_audit():
 keys=['panel','model','task','seed','link','method']
 devices=t('shared_devices')
 u=t('client_macro_f1');assert len(u)==155520
 assert u[keys+['receiver']].equals(devices[keys+['receiver']])
 acc,macro=counts('client',devices)
 eq(acc,devices.acc);eq(macro,u.macro_f1);eq(macro-u.original_f1,u.delta_pp)
 ids=keys[:-1]+['receiver']
 d=u[u.method=='baseline'].set_index(ids).macro_f1
 eq(d.loc[pd.MultiIndex.from_frame(u[ids])],u.original_f1)
 g=u.assign(v=macro,fall=u.delta_pp.lt(-1.e-12)).groupby(keys)
 v=g.v.agg(['size','mean']);assert len(v)==6480 and (v['size']==24).all()
 z=t('shared_outcomes').set_index(keys).loc[v.index]
 eq(v['mean'],z.mean_client_f1)
 eq(g.fall.sum(),z.f1_down)
 print("recomputed per-terminal macro F1 and decreases:",len(u))
def training_counts():
 a=t('final_score_rows')
 keys=['model','task','head','method','seed']
 assert len(a)==2844 and not a.duplicated(keys+['panel']).any()
 acc,f1=counts('final',a)
 eq(acc,a.accuracy);eq(f1,a.macro_f1)
 eq(100*a.correct/a.n,a.accuracy)
 def match(panel,r,ident,score,f):
  q=a[a.panel==panel].set_index(ident).sort_index()
  p=r.set_index(ident).sort_index()
  assert q.index.equals(p.index)
  eq(q.accuracy,p[score]);eq(q.macro_f1,p[f])
 for label in ['equal','wider','repeat']:match(label,t(label+'_seeds'),keys,'acc','f1')
 match('journal',t('locked_curves').loc[lambda frame:frame['round'].eq(360)],[k for k in keys if k!='head'],'accuracy','f1')
 for panel,rule,shift in [('protected','rounds',''),('original','rounds','orig_'),('at_cap','cap','orig_')]:
  match(panel,t('noack_pairs').query('rule==@rule'),[k for k in keys if k!='head'],shift+'acc',shift+'f1')
 print('recomputed endpoint accuracy and macro F1 for',len(a),'reported configurations including reuse')
def target_sequences():
 w=t("wire_trajectories"); g=t("wire_groups")
 assert len(w)==2160 and len(g)==144 and not w.duplicated(['arm','model','task','seed','link']).any()
 assert w['n'].eq(360).all() and w.matched.eq(w.n).all() and w.seq0.equals(w.seq1)
 assert w.matched.sum()==777600
 assert w.source.nunique()==2160
 keys=['arm','model','task','seed']
 m=w.groupby(keys)
 assert m['first'].nunique().eq(1).all()and m['order'].nunique().eq(1).all()
 z=g.set_index(keys).sort_index()
 assert z.index.equals(m.size().index)
 eq(z.n,m.size());eq(z.unique_paths,m['seq0'].nunique())
 assert z.unique_paths.eq(15).all()and z.different_pairs.eq(105).all()
 assert z.first_change.eq(2).all()and z.min_diff.ge(358).all()
 print('target summaries from paired original and protected paths:',len(w),'runs,',w.matched.sum(),'rounds')
def replicate_order():
 a=t('final_score_rows')
 b=t('seed_peers')
 c=t('seed_counts')
 keep=['ffa','flex','rot','fedex','fedotab','fedsb']
 trials=['fedtwincast','right','low','shaped']
 ids=['panel','model','task','head','seed']
 rows=a.loc[a.panel.isin(['equal','wider','repeat'])]
 assert len(rows)==2160 and rows.groupby(ids).n.nunique().max()==1
 r=rows.pivot(index=ids,columns='method',values='correct')
 assert not r.isna().any().any() and set(r)==set(keep+trials)
 assert len(b)==864 and len(c)==144
 total=rows.groupby(ids).n.max().sort_index()
 for arm in trials:
  out=b.loc[b.method==arm].set_index(ids).sort_index()
  assert out.index.equals(r.index)
  external=r[keep].max(axis=1);g=r[arm]-external
  eq(out.correct,r[arm]);eq(out.max_correct,external);eq(out.extra_correct,g)
  eq(out.point_delta,100*g/total)
  head=(g>0).astype(int)
  tail=(g<0).astype(int)
  eq(out.ahead,head);eq(out.behind,tail);eq(out.tied,1-head-tail)
  more=r[arm]>r[keep+([] if arm=='right'else['right'])].max(axis=1)
  allm=r[arm]>r.drop(columns=arm).max(axis=1)
  eq(out.lead_including_full,more+0);eq(out.ahead_all,allm+0)
  agg=out.groupby(level=ids[:-1])[['ahead','tied','behind','lead_including_full','ahead_all']].sum()
  y=c.loc[c.method==arm].set_index(ids[:-1]).sort_index()
  assert agg.index.equals(y.index)
  eq(y[['hi','eq','lo','hi_full','hi_all']],agg)
 print('checked each per-seed comparison against all six external procedures and Full B:',len(b))
def multi_scores():
 # Enumerate every ordered resample rather than using compressed multiplicities.
 import itertools
 seq=np.array(list(itertools.product(range(6),repeat=6)))
 assert seq.shape==(46656,6)
 E=['fedex','fedotab','fedsb','ffa','flex','rot'];arms=['right','fedtwincast','low','shaped']
 idx=['panel','model','task','head','method']
 j=t('joint_seed').set_index(idx+['seed']).sort_index()
 c=t('joint_intervals').set_index(idx+['metric']).sort_index()
 assert j.index.is_unique and c.index.is_unique and len(j)==576 and len(c)==288
 for panel in ['wider','repeat']:
  data=t(panel+'_seeds')
  for key,r in data.groupby(['model','task','head']):
   met=['acc','f1','ce']
   stack=np.stack([r.pivot(index='seed',columns='method',values=m).sort_index()[E+arms].to_numpy()for m in met],axis=-1)
   stack[:,:,2]*=-1
   assert stack.shape==(6,10,3)
   mean=stack.mean(0)
   x=np.zeros((len(seq),10,3))
   for k in range(6):x+=stack[seq[:,k]]/6
   b=x[:,:6].max(axis=1)
   for i,a in enumerate(arms,6):
    addr=(panel,*key,a)
    g=j.loc[addr]
    assert g.index.tolist()==sorted(r.seed.unique())
    ctl=stack[:,i]-stack[:,:6].max(1)
    eq(g[['accuracy','macro','loss']],ctl)
    ext=(ctl>1e-10).all(1)
    eq(g.joint,ext)
    if i!=6:ext=ext&((stack[:,i]-stack[:,6])>1e-10).all(1)
    eq(g.jointB,ext)
    q=c.loc[addr].loc[met]
    eq(q.gap,mean[i]-mean[:6].max(0))
    eq(q[['lo','hi']],np.quantile(x[:,i]-b,[.025,.975],axis=0,method='inverted_cdf').T)
 print('Three-metric audit: 576 comparisons and all 288 pointwise intervals checked')
dec();paired();pairs_from_counts();service();extra_cost();cap();longitudinal();class_audit();target_sequences()
if not args.partial:final();locked_seeds();windows();training_counts();replicate_order();multi_scores()
print('CHECKS PASSED')
