"""An exploratory comparison at a common, cost-derived delivery checkpoint.
Select the round using only the byte ledgers. Reuse the locked selections.
Stage 'initial' does not read any score produced by the replication campaign.
"""
from evolution import *
from fresh_check import COHORT,trace
def early(q,ceiling,t):
 ck=q['ticks']
 assert np.array_equal(ck,tickset(360))
 totals=q['cost'];assert totals.shape==(360,9)
 assert np.array_equal(totals[:,4:8].sum(1),totals[:,8])
 step=np.arange(1,361,dtype='i8')
 assert np.all(totals[:,5]==8*padded(2560)*step)
 assert np.all(totals[:,6]==8432*step)
 assert np.all(totals[:,7]==1054*step-23*np.minimum(12,step))
 assert np.all(totals[:,4]==totals[0,4])
 index=np.flatnonzero(totals[ck[1:]-1,8]<=ceiling)[-1]+1
 j=int(ck[index])
 assert j==240 and ck[index+1]==246
 assert np.all(np.diff(totals[:,8])>0)
 assert totals[j-1,8]<=ceiling<totals[245,8]
 y=q['ty'];p=q['tpred'];m=q['test']
 scorecheck(y,p,m,SPEC[t][0])
 scorecheck(q['vy'],q['vpred'],q['valid'],SPEC[t][0])
 # At 240 the CE is an aggregate read directly from the trajectory.
 # The saved per-request CE is the 360-round endpoint, never use it here.
 return p[index],m[index]*[100.,100.,1.],totals[j-1,4:],int(totals[245,8])
def measure(root,out,scripts,both,models=MODELS,tasks=TASKS):
 rows=[];results=[];tab=[];sweep=[]
 for x,t in itertools.product(models,tasks):
  base=root/'analysis'
  for cohort,ss in [('initial',SEEDS)]+([('replicate',COHORT)] if both else []):
   key=dict(cohort=cohort,model=x,task=t)
   peers=NAMED+(['sb16'] if cohort=='initial' else [])+['right','avg']
   arms=peers+['shaped']
   cap=[];chk={};init={}
   for r in SEEDS:
    _,_,_,bp,_,_,_,_=read_one(root,x,t,r,'sb16')
    assert bp[1]==360*8*padded(2048) and bp[2]==360*padded(2048) and bp[3]==0
    cap.append(int(bp[-1]))
   assert len(set(cap))==1
   limit=cap[0]
   h=[];scores=[];bill=[];curves=[];spent=[];vtrack=[]
   for m in arms:
    H=[];M=[];B=[]
    for s in ss:
     if cohort=='initial':
      yy,pp,a,b,u,v,sh,_=read_one(root,x,t,s,m)
      if m=='shaped':
       f=locate(base,x,t,m,s);assert digest(f)==sh
       z=readz(f);assert np.array_equal(yy,z['ty'])
     else:
      r,hit,valid=trace(root,scripts,x,t,'replicate',m,s,chk)
      f=base/'fresh_seeds'/x/t/'replicate'/f'{m}_{s}.npz'
      z=readz(f)
      yy=z['ty'];pp=z['tpred'][-1];a=z['test'][-1]*[100.,100.,1.]
      u=r['roster'];v=r['readout'];b=z['cost'][-1,4:];sh=r['sha']
      assert np.array_equal(hit,pp==yy) and np.array_equal(valid,z['valid'])
     assert np.array_equal(yy,init.setdefault('y',yy)) and (u,v)==init.setdefault(s,(u,v))
     if m=='shaped':
      pp,a,b,beyond=early(z,limit,t)
      curves.append(z['test']);vtrack.append(z['valid'])
      spent.append(np.r_[z['cost'][0,4],z['cost'][z['ticks'][1:]-1,8]])
     assert int(b[:4].sum())==int(b[4])
     H.append(pp==yy);M.append(a);B.append(b)
     rows.append(dict(**key,method=m,seed=s,round=240 if m=='shaped' else 360,cap=limit,
       acc=a[0],f1=a[1],ce=a[2],init=b[0],up=b[1],down=b[2],ack=b[3],total=b[4],sha=sh))
    h.append(H);scores.append(M);bill.append(B)
   ck=tickset(360);win,stable=stability(ck,np.asarray(vtrack),t)
   c=np.array(curves);sp=np.asarray(spent)
   assert np.all(sp==sp[0])
   for i,n in enumerate(ck):
    z=dict(**key,method='shaped',round=int(n),total=sp[0,i],cap=limit)
    for j,f in enumerate(['acc','f1','ce']):put(z,f,c[:,i,j]*(1 if f=='ce'else 100.))
    sweep.append(z)
   score=np.asarray(scores);bills=np.asarray(bill)
   hits=np.asarray(h,dtype='i1');acc=score.mean(1);cost=bills.mean(1)
   assert np.allclose(100*hits.mean(2),score[:,:,0],atol=1e-12,rtol=0)
   assert (bills[:-1,:,-1]>=limit).all()
   assert np.all(bills[-1,:,-1]==sp[0,list(ck).index(240)])
   assert np.all(bills[-1,:,-1]<=limit) and beyond>limit
   boot=mixed(hits)
   for j,m in enumerate(arms):
    z=dict(**key,method=m,round=240 if m=='shaped' else 360)
    for k,f in enumerate(['acc','f1','ce']):put(z,f,score[j,:,k])
    for k,f in enumerate(['init','up','down','ack','total']):z[f]=cost[j,k]
    tab.append(z)
   groups=[('six',6)]+([('augmented',7)] if cohort=='initial' else [])+[('all',len(peers))]
   for label,k in groups:
    i=np.argmax(acc[:k,0]);j=np.argmax(acc[:k,1]);l=np.argmin(acc[:k,2]);bidx=np.argmin(cost[:k,4])
    gap=boot[-1]-boot[:k].max(0)
    diff=hits[-1]-hits[i]
    z=dict(**key,scope=label,variant="shaped",step=240,stable=stable or '',stable_by_stop=int(stable is not None and stable<=240),
       cap=limit,charge=cost[-1,4],charge_next=beyond,left=limit-cost[-1,4],
       cheapest=arms[bidx],cost_gap=cost[-1,4]-cost[bidx,4],acc=acc[-1,0],ref=arms[i],
       acc_best=acc[i,0],margin=acc[-1,0]-acc[i,0],f1=acc[-1,1],f1_ref=arms[j],
       f1_best=acc[j,1],f1_gap=acc[-1,1]-acc[j,1],ce=acc[-1,2],ce_ref=arms[l],
       ce_best=acc[l,2],loss_gap=acc[-1,2]-acc[l,2],gained=int((diff>0).sum()),lost=int((diff<0).sum()),
       ahead=int((score[-1,:,0]>score[:k,:,0].max(0)).sum()))
    z['lower'],z['upper']=np.percentile(gap,[2.5,97.5])
    z['joint_lower'],z['joint_upper']=np.percentile(gap,[2.5/6,100.-2.5/6])
    assert np.isclose(100*diff.mean(),z['margin'])
    results.append(z)
    if label=='six':print(x,t,cohort,stable,arms[i],*[round(z[y],4) for y in ('acc','margin','lower','upper','joint_lower','f1_gap','loss_gap')])
 for tag,lst in [('envelope',results),('scores',tab),('seeds',rows),('curves',sweep)]:emit(out/('early_'+tag+'.csv'),lst)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('root',type=Path)
 p.add_argument('--output',type=Path,required=True)
 p.add_argument('--scripts',type=Path)
 p.add_argument('--both',action='store_true')
 a=p.parse_args();assert __debug__
 measure(a.root,a.output,a.scripts or a.root/'scripts',a.both)
