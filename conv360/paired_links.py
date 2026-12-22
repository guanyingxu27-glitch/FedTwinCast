"""Paired diagnostics for the existing wireless arm. Read traces only. See ABLATION.md."""
from pathlib import Path
import numpy as np, pandas as pd
import json,io,hashlib,sys
from terminal_pairs import save
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'results'; OUT=ROOT/'tables'/'readout'
ARMS={'original':'wire','shared':'analysis/view_radio','low':'analysis/low_radio','shaped':'analysis/shaped_radio'}
A=DATA/'analysis'
KEYS=['model','task','seed']
def tab(name):return pd.read_csv(OUT/(name+'.csv'))
def get(path):
 block=path.read_bytes();meta=json.loads(path.with_suffix('.json').read_text(encoding='utf-8-sig'))
 assert hashlib.sha256(block).hexdigest()==meta['sha'],path
 return np.load(io.BytesIO(block),allow_pickle=False)
def scores(labels,v):
 labels=labels.astype(int);v=v.astype(int)
 k=max(labels.max(),v.max())+1
 cm=np.bincount(labels*k+v,minlength=k*k).reshape(k,k)
 ct=cm.sum(1);ix=ct>0
 return np.array([(labels==v).mean(),np.mean(2*np.diag(cm)[ix]/(cm.sum(0)+ct)[ix])])
def split_counts(y,p):
 # The model evaluator permutes each split, round-robins over 24 devices and removes padding.
 order=np.random.default_rng(1789).permutation(len(y))
 owner=np.empty(len(y),int);owner[order]=np.arange(len(y))%24
 before,after=p==y[None,:]
 return np.stack([np.bincount(owner[i],minlength=24)for i in (before&~after,after&~before,p[0]!=p[1])])
def check_scores(y,p,metric):
 assert np.isclose(scores(y,p),metric[:2],atol=1e-11,rtol=0).all()
def panel(a,m,t,seed,link,labels,slot):
 key=dict(model=m,task=t,seed=seed,link=link)
 rel=DATA/ARMS[a]/m/t
 if a=='original':rel=rel/'transfer'
 fn=f's{seed}_p{link:02d}'
 raw=[];comp=[]
 with get(rel/(fn+'.npz'))as d:
  assert int(d['seed'])==seed and int(d['panel'])==link and str(d['task'])==t and str(d['model'])==m
  assert tuple(d['method'][[0,4]])==('baseline','fedtwincast')
  assert np.array_equal(d['ticks'][-5:],np.arange(336,361,6))
  assert not d['unresolved'].any()
  ref=d['loss'][-1];dz=ref[4]-ref[0];assert dz.max()<=0 and len(dz)==24
  hw=str(d['hardware'])
  splits=[]
  for split,flag in [('valid','v'),('test','t')]:
   y=d[flag+'y'];pred=d[flag+'pred'];metrics=d[split]
   assert pred.shape==(66,2,len(y))
   assert np.allclose((pred==y).mean(-1),metrics[:,:,0],atol=1e-12,rtol=0)
   for z,r in zip(pred[-1],metrics[-1]):check_scores(y,z,r)
   splits.append(split_counts(y,pred[-1]))
   if split=='test':assert np.array_equal(pred[-1],d['last'][[0,4]])
   for i in range(-5,0):
    diff=metrics[i,1]-metrics[i,0]
    b,c=pred[i]==y
    fixed=int((c&~b).sum());lost=int((b&~c).sum())
    assert np.isclose(diff[0]*len(y),fixed-lost,atol=1e-9)
    raw.append(dict(arm=a,**key,hardware=hw,split=split,round=int(d['ticks'][i]),n=len(y),fixed=fixed,lost=lost,
       acc_pp=100*diff[0],f1_pp=100*diff[1],ce=diff[2],base_acc=100*metrics[i,0,0],work_acc=100*metrics[i,1,0]))
  z=splits[1]
  assert np.all(z[:,dz==0]==0)
  assert np.array_equal(z,labels.loc[a,m,t,seed,link][['lost','fixed','changed']].to_numpy().T)
  paired=[]
  for j in range(24):
   val,test=[int(f[1,j]-f[0,j])for f in splits]
   paired.append(dict(arm=a,**key,receiver=j,reduced=int(dz[j]<0),val_net=val,test_net=test,val_sign=int(np.sign(val)),test_sign=int(np.sign(test))))
  if a=='shaped':
   assert int(d['payload_bytes'])==2560
   assert np.array_equal(d['feedback'],slot['feedback'][link])
   f=N[(m,t,seed)]
   assert f[1:]==(7695360,3035520)
   spend=sum(f)+int(d['feedback'].sum())
   zs=d['test'][-1,1]
   for k in (3,6):
    p=A/'sb_wire'/'shared'/m/t/(fn+f'_k{k}.npz')
    with get(p) as b:
     assert int(b['seed'])==seed and int(b['panel'])==link and int(b['k'])==k
     assert str(d['roster'])==str(b['roster']) and np.array_equal(d['active'],b['active'])
     assert np.array_equal(b['updated'],(slot['observed'][link].sum(-1)>=k).T)
     assert all(np.array_equal(d[s],b[s]) for s in ('ticks','vy','ty'))
     bt=b['test'];bp=b['tpred'];ts=b['ticks']
     assert np.array_equal(bp[0],d['tpred'][0,1])
     cost=b['cost'][:,8].astype(int)
     assert np.all(np.diff(cost)==41950) and cost[-1]>spend
     for band,cap in [('matched_horizon',int(cost[-1])),('matched_ceiling',spend)]:
      max_step=int((cost<=cap).sum())
      j=int(np.flatnonzero(ts<=max_step)[-1]);step=int(ts[j])
      assert 0<=max_step-step<=5 and step>0 and spend<=cap
      check_scores(y,bp[j],bt[j])
      delta=zs-bt[j]
      comp.append(dict(**key,k=k,hardware=hw,band=band,cap=cap,ours_spent=spend,rival_spent=int(cost[step-1]),
        max_rival_round=max_step,last_recorded=step,ours_acc=100*zs[0],rival_acc=100*bt[j,0],acc_diff=100*delta[0],
        ours_f1=100*zs[1],rival_f1=100*bt[j,1],f1_diff=100*delta[1],ours_ce=zs[2],rival_ce=bt[j,2],ce_diff=delta[2]))
 return raw,comp,paired
def hardware(frame,keys,numeric):
 # First average panels within base-station identity, then the four hardware identities.
 g=frame.groupby(keys+['hardware'])[numeric].mean()
 assert (g.groupby(keys).size()==4).all()
 return g.groupby(keys).mean().reset_index()
def run(preview):
 global N
 N={(r.model,r.task,r.seed):(r.init,r.up,r.down) for r in tab('factorial_seeds').query("cell=='F111'").itertuples()}
 assert len(N)==36
 labels=tab('terminal_changes').set_index(['arm',*KEYS,'link','receiver']).sort_index()
 sk=A/'masks360.npz';assert hashlib.sha256(sk.read_bytes()).hexdigest()=='899234e5537f16aff6fd04b9ce2ef74d2a8fd32eb28af55c03182dec45d5b33b'
 d=np.load(sk);slot={k:d[k]for k in ('feedback','observed')};d.close()
 rows=[];cmp=[];allpairs=[]
 for a in ARMS:
  for m,t,seed in sorted(N):
   for link in range(15):
    obs,cp,prs=panel(a,m,t,seed,link,labels,slot)
    rows+=obs;cmp+=cp;allpairs+=prs
   if preview:break
  print(a,len(rows),flush=True)
 if preview:return
 assert len(rows)==21600 and len(cmp)==2160 and len(allpairs)==51840
 data=pd.DataFrame(rows);wire=pd.DataFrame(cmp);pairs=pd.DataFrame(allpairs)
 kt=['arm',*KEYS,'split','round'];met=['acc_pp','f1_pp','ce','base_acc','work_acc']
 sem=hardware(data,kt,met)
 means=sem.groupby(['arm','model','task','split','round'])[met].mean().reset_index()
 for a in ARMS:
  ref=tab(a+'_radio_curves')
  ref=ref[ref.method.eq('fedtwincast')&ref['round'].ge(336)].copy()
  ref['split']=ref['split'].replace({'validation':'valid','val':'valid'})
  g=means[means.arm.eq(a)].merge(ref,on=['model','task','split','round'],validate='one_to_one')
  assert len(g)==60 and np.allclose(g.acc_pp,g.accuracy_delta,atol=1e-7), (a,len(g),ref['split'].unique())
 wired=hardware(wire,['band',*KEYS,'k'],['cap','ours_spent','rival_spent','max_rival_round','last_recorded','ours_acc','rival_acc','acc_diff','ours_f1','rival_f1','f1_diff','ours_ce','rival_ce','ce_diff'])
 checks=wired[wired.band.eq('matched_horizon')].merge(tab('coded_shared_shaped_seeds'),on=[*KEYS,'k'],suffixes=('','_previous'),validate='one_to_one')
 assert len(checks)==72
 for col in ('acc_diff','f1_diff','ce_diff'):
  assert np.allclose(checks[col],checks[col+'_previous'],atol=1e-7),col
 stats=wired.groupby(['band','model','task','k']).mean(numeric_only=True).drop(columns=['seed']).reset_index()
 print(stats.groupby('band').agg({'acc_diff':['min','max'],'last_recorded':['min','max'],'ce_diff':['min','max']}))
 print(means.groupby(['arm','split']).acc_pp.mean())
 cross=pairs[pairs.reduced==1].groupby(['arm','val_sign','test_sign']).size().reset_index(name='count')
 print(cross[cross.arm.eq('original')])
 if '--record' in sys.argv:
  for name,frame in [('late_panel',data),('late_means',means),('link_controls',wire),('link_seeds',wired),('link_results',stats),('signs',pairs),('sign_table',cross)]:
   save('ablation_'+name,frame.to_dict('records'))
if __name__=='__main__':run('--preview' in sys.argv)
