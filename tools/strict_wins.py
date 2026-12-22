"""Count strict wins against the strongest eligible peer, without pooling seeds.

Every seed is a block, every method sees each test request. A tied accuracy
does not count as a win. Dropping a method from a budget comparison is
allowed only if an independently verified one-round cost exceeds the cap.
"""
import argparse,itertools,csv,math
from pathlib import Path
from statistics import fmean
NAMES=('ffa','flex','rot','fedex','fedotab','fedsb')
CELLS=list(itertools.product(('q15','q30'),('massive','clinc','banking')))
K=('acc','f1','ce')
def data(d,n):
 with (d/(n+'.csv')).open('r',encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def save(d,n,r):
 p=d/(n+'.csv')
 p.parent.mkdir(exist_ok=True,parents=True)
 with p.open('w',encoding='utf-8-sig',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
def check(a,b,tol=1.e-8):assert math.isfinite(a) and abs(a-b)<tol,(a,b)
def closest(tab,keys):
 out=[u for u in tab if all(u.get(k)==v for k,v in keys.items())]
 assert len(out)==1,keys
 return out[0]
def robust(b):return min(b) if b else None
def process(d,output,cohorts,rules):
 allrows=[];detail=[];byrule=[]
 for c in cohorts:
  first=c=='initial'
  sds=list(range(62001,62007)) if first else list(range(62101,62107))
  for mode in rules:
   nominal=mode=='fixed'
   inp=('strong'if first else 'fresh')if nominal else 'delivery'
   items=data(d,inp+'_seeds');groups=data(d,inp+'_envelope')
   if not nominal:
    items=[u for u in items if u['cohort']==c and u['band']==mode]
    groups=[u for u in groups if u['cohort']==c and u['band']==mode]
   if mode=='tight':skip=data(d,'narrow_infeasible')
   bins=[]
   for x,t in CELLS:
    key=dict(model=x,task=t)
    base=dict(cohort=c,band=mode,**key)
    elig=[u for u in items if (u['model'],u['task'])==(x,t)]
    peers=set(u['method'] for u in elig)-{'shaped'}
    if nominal:
     assert set(NAMES)<=peers
     peers=set(NAMES)
    else:
     required={m+str(b) for m in NAMES for b in (32,16,4)}
     if mode=='tight':
      excluded={a['method']for a in skip if a['model']==x and a['task']==t and float(a['needed'])>float(a['cap'])}
      assert excluded=={'fedex32','fedotab32'}
      required-=excluded
     assert not(required-peers) and peers-required<={'window'},(required,peers)
     assert all(int(float(u['total']))<=int(float(u['cap']))for u in elig)
     assert len(set(u['cap']for u in elig))==1
    ref=closest(groups,dict(**key,**((dict(comparison='six',variant='shaped')if first else dict(scope='six')) if nominal else {})))
    peers=sorted(peers)
    rows={m:[closest(elig,dict(seed=str(sd),method=m)) for sd in sds]for m in ['shaped']+peers}
    count=dict(**base,peers=len(peers))
    def delta(j=None):
     def read(k,m):
      v=[float(r[k])for r in rows[m]]
      return v[j]if j is not None else fmean(v)
     a={}
     for k in K:
      sign=-1 if k=='ce'else 1
      hit=max(peers,key=lambda p:sign*read(k,p))
      m=read(k,'shaped');b=read(k,hit);v=sign*(m-b)
      assert math.isfinite(v)
      a[k]=m;a[k+'_best']=b;a[k+'_peer']=hit
      a[k+'_adv']=v if abs(v)>1e-9 else 0.
      a[k+'_win']=int(a[k+'_adv']>0.)
     a['wins_all']=int(all(a[k+'_win']for k in K))
     return a
    mids=delta()
    for k,f,a in [('acc','margin',1),('ce','loss_gap',-1),('f1','f1_gap',1)]:
     check(mids[k+'_adv'],float(ref[f])*a)
    children=[]
    for j,sd in enumerate(sds):
     row=dict(**base,seed=sd,**delta(j),source=inp+'_seeds',sha=rows['shaped'][j]['sha'])
     children.append(row);detail.append(row)
    for k in K:
     count[k+'_seeds']=sum(u[k+'_win']for u in children)
     count[k+'_ties']=sum(u[k+'_adv']==0. for u in children)
    count['joint_seeds']=sum(u['wins_all']for u in children)
    count['all_mean']=mids['wins_all']
    count['all_accuracy']=int(count['acc_seeds']==len(sds))
    count['all_joint']=int(count['joint_seeds']==len(sds))
    count['lower']=float(ref['lower']);count['upper']=float(ref['upper'])
    count['joint_lower']=float(ref['joint_lower']);count['joint_upper']=float(ref['joint_upper'])
    count.update(mids)
    assert count['acc_seeds']==int(ref['seeds_ahead'if nominal and first else 'ahead'])
    assert 0<=count['joint_seeds']<=min(count[k+'_seeds']for k in K)
    allrows.append(count);bins.append(count)
   assert len(bins)==6
   out=dict(cohort=c,band=mode,cells=len(bins),trials=len(bins)*6)
   for k in K:
    out[k+'_means']=sum(z[k+'_win']for z in bins)
    out[k+'_wins']=sum(z[k+'_seeds']for z in bins)
    out[k+'_ties']=sum(z[k+'_ties']for z in bins)
    out[k+'_min']=min(z[k+'_adv']for z in bins)
    out[k+'_max']=max(z[k+'_adv']for z in bins)
   out['joint_means']=sum(z['wins_all']for z in bins)
   out['joint_wins']=sum(z['joint_seeds']for z in bins)
   out['above_zero']=sum(z['lower']>0. for z in bins)
   out['simul_above']=sum(z['joint_lower']>0. for z in bins)
   print(mode,c,'acc, macro F1, CE, all three:',*[out[k+'_wins']for k in (*K,'joint')],'/',out['trials'])
   byrule.append(out)
 assert len(allrows)==len(cohorts)*len(rules)*6 and len(detail)==len(allrows)*6
 for f,x in [('units',allrows),('trials',detail),('totals',byrule)]:save(output,'strict_'+f,x)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('tables',type=Path)
 p.add_argument('--output',type=Path)
 p.add_argument('--cohorts',nargs='+',choices=['initial','replicate'],default=['initial','replicate'])
 p.add_argument('--rules',nargs='+',choices=['fixed','wide','tight'],default=['fixed','wide','tight'])
 a=p.parse_args()
 assert __debug__
 process(a.tables,a.output or a.tables,a.cohorts,a.rules)
