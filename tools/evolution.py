"""Expanded validation locks, common validation targets and test-set gains.
Run after strong.py has checked the selected test points. Selection never
depends on these trajectories. FP16 Fed-SB has sparse endpoints only.
"""
from strong import *
def locate(home,x,t,m,sd):
 if m in ('single','tuned','low','dual'):
  slug={'single':'single_frame','tuned':'tuned_frame','low':'lowlift','dual':'binary_frame'}[m]
  return home/slug/x/t/'held'/f'{sd}.npz'
 if m in ('identity','shaped'):return home/'packetshape'/x/t/m/'held'/f'{sd}.npz'
 k=js(home/'shared_range'/x/t/'selection.json')['choice'][m]
 return home/('shared_range' if k>=7 else 'paired')/x/t/'held'/f'{m}_{sd}_{k}.npz'
def compare(root,out,tuned,dual):
 orders=NAMED+['avg','right','fedtwincast','low','single','identity','shaped']
 if tuned:orders+=['tuned']
 if dual:orders+=['dual']
 curves=[];targets=[];pairs=[];seedscores=[];ends=[];classes=[];windows=[]
 c=tickset(360);jj=np.searchsorted(c,np.arange(6,361,6))
 assert np.array_equal(c[jj],np.arange(6,361,6))
 for x,t in itertools.product(MODELS,TASKS):
  group=dict(model=x,task=t)
  yy={};pred={};end={};seq={}
  for m in orders+['sb16']:
   key=dict(**group,method=m)
   ylist=[];vl=[];cd=[];test=[];loss=[];cost=[];ek=[]
   for sd in SEEDS:
    y,pi,stats,vol,ro,rd,dg,scope=read_one(root,x,t,sd,m)
    assert np.array_equal(y,yy.setdefault('y',y)) and (ro,rd)==yy.setdefault(sd,(ro,rd))
    row=dict(**key,seed=sd,source=scope,sha=dg)
    row.update(zip(['acc','f1','ce','init','up','down','ack','total'],[*stats,*vol]))
    seedscores.append(row);ylist.append(pi);ek.append(stats)
    if m=='sb16':continue
    f=locate(root/'analysis',x,t,m,sd)
    assert digest(f)==dg
    z=readz(f,['ticks','valid','vy','vpred','train','test','ty','tpred','cost','tce'])
    assert np.array_equal(z['ticks'],c) and np.array_equal(z['tpred'][-1],pi)
    assert z['train'].shape==z['test'].shape==z['valid'].shape==(66,3)
    assert z['cost'].shape==(360,9) and np.all(z['cost'][:,4:8].sum(1)==z['cost'][:,8])
    assert np.isfinite(z['train']).all()
    for a,b,r in [('vy','vpred','valid'),('ty','tpred','test')]:
     assert np.array_equal(z[a],yy.setdefault(a,z[a]))
     scorecheck(z[a],z[b],z[r],SPEC[t][0])
    vl.append(z['valid']);test.append(z['test']);loss.append(z['train'][:,2]);cost.append(z['cost'][:,4:])
    cd.append((z['vpred']==z['vy']).sum(1))
   pred[m]=np.stack(ylist);end[m]=np.stack(ek)
   record=dict(**key)
   for j,name in enumerate(['acc','f1','ce']):put(record,name,end[m][:,j])
   ends.append(record)
   if m=='sb16':continue
   vals=np.stack(vl);b=np.stack(cost)
   ticks=np.stack(test);n=np.stack(cd).sum(0)
   w,stable=stability(c,vals,t)
   windows.extend([dict(**key,**a)for a in w])
   seq[m]=(n,b,w,stable)
   # Numbers refer to the same held-out model checkpoint for every series.
   a=np.concatenate([100*ticks[:,:,:2],ticks[:,:,2:],100*vals[:,:,:1],vals[:,:,2:],np.stack(loss)[:,:,None]],axis=-1)
   vv=ci(a)
   for j,r in enumerate(c):
    rec=dict(**key,round=int(r))
    for k,stat in enumerate(['test_acc','test_f1','test_ce','val_acc','val_ce','train_ce']):
     for part,dev in zip(vv,['','_lo','_hi']):rec[stat+dev]=part[j,k]
    amount=b[:,r-1].mean(0) if r else [b[0,0,0],0,0,0,b[0,0,0]]
    rec.update(zip(['init','up','down','ack','total'],amount))
    assert abs(rec['total']-sum(amount[:4]))<1.e-6
    curves.append(rec)
   assert abs(record['acc']-curves[-1]['test_acc'])<1.e-9
  start=int(seq['right'][0][0])*5;finish=int(seq['right'][0][-5:].sum())
  den=5*6*SPEC[t][2]
  assert finish>start
  for m,(n,b,w,stable) in seq.items():
   assert 5*n[0]==start
   hits=np.convolve(n[jj],np.ones(5,dtype='i8'),'valid')
   for level in (50,75,90,95,100):
    ok=(hits-start)*100>=(finish-start)*level
    keep=np.minimum.accumulate(ok[::-1])[::-1]
    dest=int(c[jj[4:]][keep][0]) if keep.any()else None
    row=dict(**group,method=m,level=level,initial=100*start/den,reference=100*finish/den,
      threshold=(100*start+(finish-start)*level)/den,first=int(c[jj[4:]][ok][0])if ok.any()else '',
      sustained=dest or '',stable=stable or '',last=100*hits[-1]/den,
      final_acc_range=w[-1]['acc_range_pp'],final_ce_range=w[-1]['ce_range_pct'])
    for j,name in enumerate(['init','up','down','ack','total']):
     row[name]=b[:,dest-1,j].mean() if dest else ''
    targets.append(row)
  refs=NAMED+['sb16'];best=max(refs,key=lambda m:end[m][:,0].mean())
  valid_classes=np.unique(y)
  for arm in ['fedtwincast','low','shaped','single']+(['tuned']if tuned else [])+(['dual']if dual else []):
   for tag,rival in [('best',best),('uncompressed','right'),('original','fedtwincast'),('unfiltered','identity'),('same_upload','low')]:
    if arm==rival:continue
    a=pred[arm]==y;b=pred[rival]==y
    bkey=dict(**group,variant=arm,comparison=tag,reference=rival)
    wins=a&~b;losses=b&~a;diff=wins.astype(int)-losses
    row=dict(**bkey,requests=a.size,corrections=int(wins.sum()),new_errors=int(losses.sum()),
      both_right=int((a&b).sum()),both_wrong=int((~a&~b).sum()),gain=100.*diff.mean())
    assert sum(row[n]for n in ('corrections','new_errors','both_right','both_wrong'))==a.size
    assert abs(row['gain']-(end[arm][:,0]-end[rival][:,0]).mean())<1.e-10
    assert abs(row['gain']-100.*(row['corrections']-row['new_errors'])/a.size)<1e-11
    changes=[]
    for k in valid_classes:
     ix=y==k
     d=int(diff[:,ix].sum());changes.append(d)
     classes.append(dict(**bkey,class_index=int(k),requests=int(ix.sum()*6),corrections=int(wins[:,ix].sum()),new_errors=int(losses[:,ix].sum()),net=d))
    assert sum(changes)==int(diff.sum())
    ch=np.array(changes)
    row.update(classes=len(ch),positive=int((ch>0).sum()),negative=int((ch<0).sum()),zero=int((ch==0).sum()))
    pairs.append(row)
  print(x,t,'best named',best,'stable',sum(int(r[-1]!=None)for r in seq.values()),'/',len(orders))
 for slug,rows in [('curves',curves),('targets',targets),('windows',windows),('changes',pairs),('classes',classes),('scores',ends),('seeds',seedscores)]:
  emit(out/('evo_'+slug+'.csv'),rows)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('root',type=Path);p.add_argument('--output',required=True,type=Path)
 p.add_argument('--include-tuned',action='store_true')
 p.add_argument('--include-dual',action='store_true')
 a=p.parse_args();assert __debug__
 compare(a.root,a.output,a.include_tuned,a.include_dual)
