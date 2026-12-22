"""Post-lock audit for same-round scores with extended competitors.
All widths and all published-method implementations stay in the report.
For each resample, reselect the strongest peer from the declared set.
Inclusion of half-precision transport is an explicit robustness control.
"""
from paired_accuracy import *
def read_one(base,x,t,sd,m):
 q=base/'analysis'
 primary=q/'triallock'/x/(t+'.json')
 extra=q/'shared_range'/x/t/'selection.json'
 lock=js(primary)
 assert js(extra)['primary']==digest(primary)
 wrapped={'single':'single_frame','low':'lowlift'}
 source='primary'
 i=-1
 if m in wrapped:
  f=q/wrapped[m]/x/t/'held'/f'{sd}.npz'
  assert js(f.with_suffix('.json'))['rate_lock']==digest(primary)
  source='upload'
 elif m=='tuned':
  folder=q/'tuned_frame'/x/t
  flag=folder/'selection.json'
  f=folder/'held'/f'{sd}.npz'
  meta=js(f.with_suffix('.json'))
  assert meta['rate_lock']==digest(primary) and meta['receipt']==digest(flag)
  assert meta['rule']==js(flag)['choice'] and js(flag)['lock']==digest(primary)
  source='optimizer_single'
 elif m in ['shaped','identity']:
  f=q/'packetshape'/x/t/m/'held'/f'{sd}.npz'
  assert js(f.with_suffix('.json'))['arm']==m
  source='optimizer'
 elif m=='sb16':
  root=q/'half_sb'/x/t
  k=js(root/'selection.json')['choices'][0]
  f=root/'held'/f'{sd}_{k}.npz'
  source='half'
 else:
  assert m in METHODS
  k=js(extra)['choice'][m]
  parent='shared_range' if k>=7 else 'paired'
  receipt=extra if k>=7 else primary
  f=q/parent/x/t/'held'/f'{m}_{sd}_{k}.npz'
  assert js(f.with_suffix('.json'))['confirm']==digest(receipt)
  source=parent
 h0=digest(f)
 assert js(f.with_suffix('.json'))['sha']==h0
 d=readz(f,['ty','test','tce','tpred','cost','roster','readout']+(['test_ticks'] if m=='sb16' else []))
 if m=='sb16':i=list(d['test_ticks']).index(360)
 else:assert len(d['tpred'])==66 and len(d['cost'])==360
 y=d['ty'];assert len(y)==SPEC[t][-1]
 pi=d['tpred'][i];me=d['test'][i]
 scorecheck(y,pi[None,:],me[None,:],SPEC[t][0],d['tce'].reshape(-1,len(y))[i][None,:])
 c=d['cost'][359,4:];assert sum(c[:4])==c[4]
 if m in ['single','tuned']:assert c[4]==c[0]+360*19406-12*23
 return y,pi,me*np.array([100.,100.,1.]),c,str(d['roster']),str(d['readout']),h0,source
def assess(base,out,spec,xx,tt,tuned=False):
 ref=NAMED+['avg','right','sb16']
 active=['fedtwincast','low','single']+(['identity','shaped']if spec else [])+(['tuned'] if tuned else [])
 names=ref+active
 cells=[];pairs=[];units=[];all_seeds=[];distributions=[]
 for x,t in itertools.product(xx,tt):
  key=dict(model=x,task=t)
  scores=[];hits=[];amount=[];pairing={}
  y=None
  for m in names:
   row=[];h=[];c=[]
   for sd in SEEDS:
    yt,pi,met,num,ro,rd,sha,setup=read_one(base,x,t,sd,m)
    if y is None:y=yt
    assert np.array_equal(y,yt)
    assert pairing.setdefault(sd,(ro,rd))==(ro,rd)
    row.append(met);c.append(num);h.append(pi==y)
    all_seeds.append(dict(**key,method=m,seed=sd,source=setup,sha=sha,acc=met[0],f1=met[1],ce=met[2],init=num[0],up=num[1],down=num[2],ack=num[3],total=num[4]))
   hits.append(h);scores.append(row);amount.append(c)
  s=np.array(scores);b=np.array(amount)
  assert np.all(b[names.index('single'),:,-1]<b[names.index('sb16'),:,-1])
  v=s.mean(1);cost=b.mean(1);hit=np.stack(hits).astype('i1');res=mixed(hit)
  assert np.allclose(v[:,0],hit.mean((1,2))*100)
  for i,m in enumerate(names):
   stat=dict(**key,method=m)
   for a,k in enumerate(['acc','f1','ce']):put(stat,k,s[i,:,a])
   for a,k in enumerate(['init','up','down','ack','total']):stat[k]=cost[i,a]
   units.append(stat)
  for which in active:
   i=names.index(which)
   for rival in ref+[u for u in active if u!=which]:
    j=names.index(rival);delta=hit[i]-hit[j]
    r=dict(**key,variant=which,rival=rival,better=int((delta>0).sum()),worse=int((delta<0).sum()))
    for l,n in enumerate(['acc','f1','ce']):put(r,n,s[i,:,l]-s[j,:,l])
    for l,n in enumerate(['init','up','down','ack','total']):r[n]=cost[i,l]-cost[j,l]
    r['lo'],r['hi']=np.percentile(res[i]-res[j],[2.5,97.5])
    pairs.append(r)
   for group,choices in [('six',NAMED),('augmented',NAMED+['sb16']),('all',ref)]:
    ids=[names.index(u) for u in choices];best=ids[int(v[ids,0].argmax())]
    item=dict(**key,variant=which,comparison=group,accuracy=v[i,0],reference=names[best],accuracy_best=v[best,0],
       margin=v[i,0]-v[best,0],f1_gap=v[i,1]-max(v[ids,1]),loss_gap=v[i,2]-min(v[ids,2]),
       bytes_gap=cost[i,-1]-min(cost[ids,-1]),down_gap=cost[i,2]-min(cost[ids,2]))
    adj=res[i]-res[ids].max(axis=0)
    item['lower'],item['upper']=np.percentile(adj,[2.5,97.5])
    item['joint_lower'],item['joint_upper']=np.percentile(adj,[2.5/6,100-2.5/6])
    item['seeds_ahead']=int(sum(s[i,:,0]>s[ids,:,0].max(0)))
    cells.append(item)
    if group=='augmented':print(x,t,which,names[best],*[round(item[k],4) for k in ['accuracy','margin','lower','upper','f1_gap','loss_gap','bytes_gap']])
  if 'tuned' in active:
   assert np.array_equal(b[names.index('single')],b[names.index('tuned')])
  if 'shaped' in active:
   assert np.array_equal(b[names.index('low')],b[names.index('shaped')])
 for name,rows in [('envelope',cells),('pairs',pairs),('methods',units),('seeds',all_seeds)]:
  emit(out/('strong_'+name+'.csv'),rows)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('root',type=Path);p.add_argument('out',type=Path)
 p.add_argument('--include-shape',action='store_true')
 p.add_argument('--include-tuned',action='store_true')
 p.add_argument('--models',nargs='+',choices=MODELS,default=MODELS)
 p.add_argument('--tasks',nargs='+',choices=TASKS,default=TASKS)
 a=p.parse_args();assert __debug__
 assess(a.root,a.out,a.include_shape,a.models,a.tasks,a.include_tuned)
