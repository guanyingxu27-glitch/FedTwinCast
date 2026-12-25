from review_inventory import *
from review_measures import J, intervals, dsummary, rowCI, multiple
import sys
P0=Z/'scripts/review_noack_plan.json'
assert fingerprint(P0).startswith('7b8417c05c70')
pp=load(P0)
fork=Z/'scripts/review_noack.py'
def check(pred,y,out):
 k=max(y.max(),pred.max())+1
 n=np.bincount(y,minlength=k);keep=n>0
 count=np.bincount(pred,minlength=k)
 tp=np.bincount(y[pred==y],minlength=k)
 f1=(2*tp[keep]/(n+count)[keep]).mean()
 assert np.isfinite(out).all() and out[2]>=0
 assert abs(out[0]-(pred==y).mean())<1e-12 and abs(out[1]-f1)<1e-12
def case(row,first):
 x=row.model;t=row.task;m=row.method;sd=int(row.seed);ref=origref(row);assert fingerprint(ref)==row.sha
 p=B/'noack'/x/t/f'{sd}_{m}.npz'
 r=load(p.with_suffix('.json'));n=r['rounds'];extra=r['extra'];u=n+extra
 assert r['sha']==fingerprint(p) and r['study']==fingerprint(P0) and r['codes'][fork.name]==fingerprint(fork)
 assert r['plan']==fingerprint(PP) and r['selection']==fingerprint(selection(x,t))
 assert (r['size'],r['task'],r['seed'],r['method'])==(x,t,sd,m) and r['rate']==locked(x,t,m)
 assert n==pp['base_rounds'] and isinstance(extra,int) and extra>=0
 with np.load(p,allow_pickle=False)as a,np.load(ref,allow_pickle=False)as b:
  verifyacc(b)
  for name in ['ticks','test','tpred','ty','wire','effects','readout','sensitivity','roster']+(['uplink']if m!='fedtwincast'else []):
   assert np.array_equal(a[name][:n]if name=='uplink'else a[name],b[name]),(p,name)
  for name in ['cost','server','rates']:assert np.array_equal(a[name][:n],b[name]),(p,name)
  assert np.array_equal(a['wire'][:13],a['alternate'][:13])
  z=a['cost'];v=a['cost0'];assert u==len(v)==len(a['alternate'])==len(a['server'])==len(a['rates'])
  assert len(z)==n and a['errors'].shape==(n,2) and np.isfinite(a['errors']).all()
  states=a['states']
  assert states.shape==(n,) and all(len(s)==64 and set(s)<=set('0123456789abcdef') for s in states)
  if 'twin_states' in a.files:
   assert np.array_equal(states,a['twin_states'])
   state_equal=int(np.count_nonzero(states==a['twin_states']))
  else:
   state_equal=len(states)
  assert len(a['ticks'])==len(a['test'])==len(a['tpred'])==len(a['baseline'])==len(a['original'])
  assert np.all(a['ticks'][1:]>a['ticks'][:-1])
  assert np.all(a['errors'][:,0]>=a['errors'][:,1]) and np.allclose(a['errors'][:,1]-a['errors'][:,0],a['effects'][:,4],rtol=1e-12,atol=1e-12)
  for c in (z,v):assert np.all(c[:,8]==c[:,4:8].sum(1))
  assert np.array_equal(v[:n,[0,1,2,4,5,6]],z[:n,[0,1,2,4,5,6]]) and np.all(v[:,[3,7]]==0)
  assert np.array_equal(z[:,3],z[:,7]) and np.array_equal(z[:,8]-v[:n,8],z[:,7])
  assert np.all(v[:,6]==np.arange(1,u+1)*8432) and np.all(v[:,5]==np.arange(1,u+1)*(2184960 if m=='fedtwincast' else 21376))
  fees=np.diff(z[:,7],prepend=0)
  unit=v[-1,8]-v[-2,8]
  assert np.all(fees>=0) and unit>0 and np.all(np.diff(v[:,8])==unit)
  assert divmod(int(fees.sum()),int(unit))==(extra,r['rem'])
  assert v[-1,8]<=z[-1,8]<v[-1,8]+unit
  assert z[-1,8]-v[-1,8]==r['rem']
  assert (not extra)or np.allclose(a['rates'][n:],r['rate']*.02,atol=1e-12,rtol=0)
  main=dict(model=x,task=t,method=m,seed=sd,rate=r['rate'])
  status=dict(**main,wire=z[-1,8],ack=z[-1,7],nominal=v[n-1,8],noack_B=v[-1,8],
              more=extra,left=r['rem'],state_equal=state_equal,matched_checks=len(a['ticks']),protected=int((a['errors'][:,0]>a['errors'][:,1]).sum()),sha=r['sha'],source=row.sha)
  y=a['ty'].astype('i8')
  records=[];pairs=[]
  def changes(p0,p1,a0,a1):
   correct0=p0==y;correct1=p1==y
   return dict(n=len(y),argmax=int((p0!=p1).sum()),fix=int((~correct0&correct1).sum()),loss=int((correct0&~correct1).sum()),
     diff_acc=(a1[0]-a0[0])*100,diff_f1=(a1[1]-a0[1])*100,diff_ce=a1[2]-a0[2],acc=a1[0]*100,orig_acc=a0[0]*100,
     f1=a1[1]*100,orig_f1=a0[1]*100,ce=a1[2],orig_ce=a0[2])
  for j,rnd in enumerate(a['ticks']):
   p0=a['baseline'][j].astype('i8');p1=a['tpred'][j].astype('i8');z0=a['original'][j];z1=a['test'][j]
   check(p0,y,z0);check(p1,y,z1);diff=changes(p0,p1,z0,z1)
   assert abs(diff['diff_acc']-100*(diff['fix']-diff['loss'])/len(y))<1e-12
   if rnd<14:assert diff['argmax']==0 and diff['diff_ce']==0
   records.append(dict(**main,t=rnd,**diff))
   assert diff['fix']+diff['loss']<=diff['argmax']<=diff['n']
  assert rnd==n
  pairs.append(dict(**main,rule='rounds',**diff))
  check(a['noack_pred'].astype('i8'),y,a['noack_final'])
  alt=changes(a['noack_pred'],p1,a['noack_final'],z1)
  if extra==0:assert alt==diff
  pairs.append(dict(**main,rule='cap',**alt))
  if first:print('checked',x,t,sd,m,extra,status['protected'],flush=True)
  return status,records,pairs,[dict(**main,t=i+1,baseline=z0,working=z1)for i,(z0,z1) in enumerate(a['errors'])]

def study(sizes,strict):
 given=J[J.method.isin(pp['methods'])&J.model.isin(sizes)]
 assert len(given)==len(sizes)*54
 s=[];curve=[];pairs=[];seen=set();gaps=[]
 for r in given.itertuples():
  p=B/'noack'/r.model/r.task/f'{r.seed}_{r.method}.npz'
  if not p.is_file():
   assert not strict,str(p)
   continue
  j=(r.model,r.task,r.method)
  d,e,f,q=case(r,j not in seen);gaps+=q
  s.append(d);curve+=e;pairs+=f;seen.add(j)
 print('complete',len(s),'/',len(given),flush=True)
 if not strict or len(sizes)!=2:return
 a=save(pd.DataFrame(s),'noack_audit')
 b=save(pd.DataFrame(curve),'noack_checkpoints')
 g=save(pd.DataFrame(pairs),'noack_pairs')
 assert len(a)==len(given) and a.protected.between(0,pp['base_rounds']-13).all()
 case_id=['model','task','seed','method']
 audit=a.set_index(case_id).sort_index()
 assert audit.index.is_unique and audit.matched_checks.eq(b.groupby(case_id).size()).all()
 assert (a.wire-a.nominal).eq(a.ack).all() and (a.wire-a.noack_B).eq(a.left).all()
 lab=['model','task','method','rule'];fields=['acc','f1','ce','orig_acc','orig_f1','orig_ce','diff_acc','diff_f1','diff_ce']
 summary=dsummary(g,lab,fields)
 per=g.groupby(lab).agg(n=('n','sum'),fix=('fix','sum'),loss=('loss','sum'),argmax=('argmax','sum')).reset_index()
 save(summary.merge(per,on=lab,validate='one_to_one'),'noack_cells')
 sub=g.groupby(['method','rule','seed'],as_index=False)[fields].mean()
 r=dsummary(sub,['method','rule'],fields)
 sums=g.groupby(['method','rule']).agg(n=('n','sum'),fix=('fix','sum'),loss=('loss','sum'),argmax=('argmax','sum')).reset_index()
 q=save(r.merge(sums,on=['method','rule'],validate='one_to_one'),'noack_overall')
 out=b[b.t>=14].copy()
 assert len(out)==108*60
 for start,u in [('by_task',['method','model','task']),('pooled',['method'])]:
  dd=out.assign(down=out.diff_acc<0,up=out.diff_acc>0).groupby(u).agg(events=('n','size'),n=('n','sum'),fix=('fix','sum'),loss=('loss','sum'),changed=('argmax','sum'),worse=('down','sum'),better=('up','sum'),acc=('diff_acc','mean'),f1=('diff_f1','mean'),ce=('diff_ce','mean')).reset_index()
  save(dd,'noack_'+start)
 z=pd.DataFrame(gaps)
 assert len(z)==len(a)*pp['base_rounds'] and np.all(z.baseline>=z.working) and (z.working>=0).all()
 assert not z.duplicated(case_id+['t']).any()
 assert z.t.between(1,pp['base_rounds']).all()
 assert z.loc[z.t<14,'baseline'].eq(z.loc[z.t<14,'working']).all()
 counts=z.assign(improved=z.baseline.gt(z.working)).groupby(case_id).improved.sum()
 assert counts.index.equals(audit.index) and counts.eq(audit.protected).all()
 z['decrease']=z.baseline-z.working
 z['relative_pct']=100*z.decrease/z.baseline.where(z.baseline>0)
 save(z,'noack_parameters')
 strata=['model','task','seed','method','t']
 cols=['n','fix','loss','argmax','diff_acc','diff_f1','diff_ce']
 d=z.merge(b[strata+cols],on=strata,how='inner',validate='one_to_one')
 d=d.query('t>=14').copy()
 assert len(d)==108*60
 d['third']=(d.t-1)//120+1
 d['down']=d.diff_acc<0;d['up']=d.diff_acc>0
 e=pd.concat([d,d.assign(method='all')],ignore_index=True)
 k=e.groupby(['method','third']).agg(first=('t','min'),last=('t','max'),points=('t','size'),n=('n','sum'),
   correct=('fix','sum'),broken=('loss','sum'),flips=('argmax','sum'),freq_up=('up','sum'),freq_down=('down','sum'),
   baseline=('baseline','median'),working=('working','median'),decrease=('decrease','median'),relative_pct=('relative_pct','median'),
   acc_pp=('diff_acc','mean'),f1_pp=('diff_f1','mean'),ce=('diff_ce','mean')).reset_index()
 methods=k[k.method!='all'];pooled=k[k.method=='all'].set_index('third').sort_index()
 assert methods.points.eq(out.groupby('method').size().reindex(methods.method).to_numpy()//3).all()
 additive=['points','n','correct','broken','flips','freq_up','freq_down']
 pd.testing.assert_frame_equal(pooled[additive],methods.groupby('third')[additive].sum(),check_dtype=False,check_exact=True)
 assert (k.correct+k.broken).le(k.flips).all() and k.flips.le(k.n).all()
 save(k,'noack_thirds')
 print(q[['method','rule','diff_acc','diff_acc_lo','diff_acc_hi','diff_f1','diff_ce','fix','loss']].round(6).to_string(index=False))
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--peek',action='store_true')
 p.add_argument('--models',nargs='+',default=pp['models'],choices=pp['models'])
 args=p.parse_args();study(args.models,not args.peek)
