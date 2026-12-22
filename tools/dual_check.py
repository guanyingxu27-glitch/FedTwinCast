"""Audit the adaptive single-packet upload with a fixed validation gate. Recompute scores, link costs and paired
contrasts independently. The known x 6 rates are fixed by uncompressed validation.
"""
from verify import *
from collections import defaultdict
def joined(root,scripts,out,phase,models,tasks):
 methods=['fedtwincast','right','avg','ffa','flex','rot','fedex','fedotab','fedsb','low']
 name='fedtwincast'
 control=js(root/'rank_choice.json')
 packet=control['bytes'];fmt=control['scheme']
 assert packet==fmt['k']*(128+256*fmt['bits']) and len(control['records'])==72
 assert packet==2560 and fmt['bits']==2 and fmt['k']==4
 packet=2*32*2+2*2048*2//8+2*8*2
 assert packet==1184 and padded(packet)==1240
 sig=digest(root/'rank_choice.json')
 diagnose=[];valout=[];result=[];lines=[];summary=[];paired=[];stages=[];allfiles=[]
 full=phase=='summary'
 for x,t in itertools.product(models,tasks):
  ref=Trial(root,scripts,x,t)
  lock=js(ref.p);idx=lock['choice'][name]
  vals=[];vtests=[];means=[];prefix=dict(model=x,task=t)
  values=defaultdict(list)
  for sd in SEEDS:
   folders=root/'binary_frame'/x/t
   valfile=folders/'val'/(str(sd)+'.npz')
   if phase=='scan' and not valfile.with_suffix('.json').exists():continue
   raw={}
   pilot=ref.getfile('val',sd,name,idx)
   assert lock['files'][pilot.name]==digest(pilot)
   q=readz(pilot)
   for part in (['val','held'] if full else ['val']):
    p=folders/part/(str(sd)+'.npz')
    j=js(p.with_suffix('.json'));d=readz(p)
    assert j['sha']==digest(p) and j['seed']==sd and j['phase']==part and j['size']==x and j['task']==t
    assert j['idx']==idx and j['choice']==sig and j['rate_lock']==digest(ref.p)
    assert all(ref.hashcode(k)==v for k,v in j['source'].items())
    assert all(np.array_equal(q[k],d[k]) for k in ['rates','roster','readout','sensitivity','vy'])
    assert np.array_equal(q['ticks'],d['ticks'][-5:])
    scorecheck(d['vy'],d['vpred'],d['valid'],SPEC[t][0])
    assert d['effects'].shape==(360,6) and not np.any(d['effects'][:,1:3]) and np.max(d['effects'][:,3])<=0
    assert d['energy'].shape==(360,5) and np.isfinite(d['energy']).all()
    assert (d['energy']>=0).all() and (d['energy'][:,4]<=d['energy'][:,1]*(1+2.e-5)+1.e-12).all()
    assert int(d['payload_bytes'])==packet and np.all(d['energy'][:,1]>0)
    for k in ['uplink','server','wire']:
     assert d[k].shape==(360,) and np.all(np.char.str_len(d[k])==64)
    raw[part]=d
    # Batch participation, including all headers and the calibration message, must match.
    old=q['cost'];new=d['cost'];amount=np.arange(1,361)*8
    assert np.array_equal(old[:,[0,2,3,4,6,7]],new[:,[0,2,3,4,6,7]])
    assert np.array_equal(new[:,1],amount*packet) and np.array_equal(new[:,5],amount*padded(packet))
    assert np.array_equal(new[:,8],new[:,4:8].sum(1))
    assert np.array_equal(new[:,6],8432*np.arange(1,361))
    assert new[-1,7]==12*1031+348*1054
    assert np.all(np.diff(new[:,8])>0)
    assert np.array_equal(new[:,8],new[:,4]+np.arange(1,361)*19406-23*np.minimum(12,np.arange(1,361)))
    allfiles.append(dict(**prefix,seed=sd,phase=part,sha=j['sha'],seconds=j['seconds'],payload=packet,total=int(new[-1,8])))
   v=raw['val']
   b0=root/'single_frame'/x/t/'val'/valfile.name
   assert digest(b0)==js(b0.with_suffix('.json'))['sha']
   old=readz(b0)
   for fld in ['rates','roster','readout','vy','cost','payload_bytes','ticks','sensitivity']:
    assert np.array_equal(old[fld],v[fld]),fld
   diag=v['diagnostic']
   assert diag.shape==(360,8,4) and np.isfinite(diag).all()
   assert np.array_equal(np.minimum(diag[:,:,0],diag[:,:,1]),diag[:,:,2])
   assert np.array_equal(diag[:,:,1]<diag[:,:,0],diag[:,:,3])
   assert np.allclose(v['energy'][:,2],diag[:,:,2].sum(1),rtol=3.e-6,atol=1.e-10)
   acc=100*np.mean(v['valid'][:,0]);base_acc=100*np.mean(old['valid'][:,0])
   ce=v['valid'][:,2].mean();base_ce=old['valid'][:,2].mean()
   frac=100*diag[:,:,3].mean()
   imp=100*(1-diag[:,:,2].sum()/diag[:,:,0].sum())
   residual=lambda z:100*np.mean(z['energy'][:,2]/z['energy'][:,1])
   count=int((v['vpred']==v['vy']).sum()-(old['vpred']==old['vy']).sum())
   denom=v['vpred'].size
   assert abs(100*count/denom-(acc-base_acc))<1.e-9
   diagnose.append(dict(**prefix,seed=sd,acc=acc,base_acc=base_acc,acc_diff=100*count/denom,correct_diff=count,trials=denom,
       ce=ce,base_ce=base_ce,ce_diff=ce-base_ce,binary_pct=frac,reduction=imp,
       residual=residual(v),old_residual=residual(old),sha=digest(valfile)))
   if not full:
    assert not {'test','tpred','ty'}.intersection(raw['val'])
    continue
   d=raw['held']
   for k,z in raw['val'].items():
    assert np.array_equal(z,d[k][-5:] if k in ('ticks','valid','vpred') else d[k]),k
   ck=tickset(360)
   assert np.array_equal(d['ticks'],ck)
   scorecheck(d['ty'],d['tpred'],d['test'],SPEC[t][0])
   scorecheck(d['ty'],d['tpred'][-1],d['test'][-1],SPEC[t][0],d['tce'])
   c=d['energy'];r=c[:,1]
   for nm in ['dual','single']+methods:
    if nm=='dual':a=d
    else:
     alt=(root/'single_frame'/x/t/'held'/f'{sd}.npz')if nm=='single' else (root/'lowlift'/x/t/'held'/f'{sd}.npz')if nm=='low' else ref.getfile('held',sd,nm,lock['choice'][nm])
     assert digest(alt)==js(alt.with_suffix('.json'))['sha']
     a=readz(alt)
     for k in ['ticks','readout','roster','vy','ty']:assert np.array_equal(a[k],d[k]),k
     assert np.array_equal(a['tpred'][0],d['tpred'][0])
     scorecheck(a['ty'],a['tpred'],a['test'],SPEC[t][0])
    # Common units throughout: pp, cross-entropy per example and bytes.
    stats=np.column_stack([100*a['test'][:,0],100*a['test'][:,1],a['test'][:,2],a['train'][:,2],100*a['valid'][:,0],a['valid'][:,2],np.vstack([[a['cost'][0,4],0,0,0,a['cost'][0,4]],a['cost'][ck[1:]-1,4:]])])
    values[nm].append(stats)
    result.append(dict(**prefix,seed=sd,method=nm,accuracy=stats[-1,0],f1=stats[-1,1],ce=stats[-1,2],train_ce=stats[-1,3],
       valid=stats[-1,4],init=int(stats[-1,6]),upload=int(stats[-1,7]),down=int(stats[-1,8]),feedback=int(stats[-1,9]),total=int(stats[-1,10]),
       fraction=100*np.mean(c[:,4]/r) if nm=='dual' else '',residual=100*np.mean(c[:,2]/r) if nm=='dual' else ''))
   vals.append(d['valid']);vtests.append(d['test'])
  if phase!='scan':
   u=[e for e in diagnose if e['model']==x and e['task']==t]
   assert len(u)==6
   obj=dict(**prefix)
   for k in ['acc','base_acc','acc_diff','ce','base_ce','ce_diff','binary_pct','reduction','residual','old_residual']:put(obj,k,[e[k] for e in u])
   obj['trials']=sum(e['trials']for e in u)
   obj['correct_diff']=sum(e['correct_diff']for e in u)
   delta=100*obj['correct_diff']/obj['trials']
   assert abs(delta-obj['acc_diff'])<1.e-9
   obj['acc_diff']=delta
   valout.append(obj)
  if full:
   for m in values:
    values[m]=np.stack(values[m]);assert values[m].shape==(6,66,11)
   for m,panel in values.items():
    col=['test_acc','test_f1','test_ce','train_ce','val_acc','val_ce','init','upload','down','ack','total']
    change=values['dual']-panel
    for i,h in enumerate(ck):
     row=dict(**prefix,method=m,round=int(h))
     for ii,k in enumerate(col):
      put(row,k,panel[:,i,ii])
     for k,ix in [('acc',0),('ce',2),('bytes',10)]:put(row,'delta_'+k,change[:,i,ix])
     lines.append(row)
    if m!='dual':
     for ii,k in enumerate(col):
      a=change[:,-1,ii]
      rec=dict(**prefix,method=m,metric=k,pos=int((a>0).sum()),tie=int((a==0).sum()),neg=int((a<0).sum()))
      put(rec,'difference',a)
      if ii>5 and np.min(panel[:,-1,ii])>0:
       rec['saved_pct']=float(np.mean(-100*a/panel[:,-1,ii]))
      else:rec['saved_pct']=''
      paired.append(rec)
   stable,entered=stability(ck,np.stack(vals),t)
   stages.extend([dict(**prefix,**r) for r in stable])
   ex=dict(**prefix,entry=entered or '',packet=packet,framed=padded(packet),idx=idx,rate=float(q['rates'][0]))
   for ii,k in enumerate(col):put(ex,k,values['dual'][:,-1,ii])
   summary.append(ex)
  print(x,t,phase,len([u for u in allfiles if u['model']==x and u['task']==t]),flush=True)
 if phase!='scan':
  emit(out/'dual_validation.csv',valout)
  emit(out/'dual_validation_seeds.csv',diagnose)
  assert len(valout)==6
  gap=np.mean([e['acc_diff']for e in valout])
  ce=np.mean([e['ce_diff']for e in valout])
  won=sum(e['correct_diff']>=0 for e in valout)
  positive=bool(gap>0 and ce<0 and won>=4)
  print('gate',positive,'acc',gap,'ce',ce,'nonnegative',won,flush=True)
  if full:assert positive
 if full:
  for nm,v in [('summary',summary),('seeds',result),('steps',lines),('pairs',paired),('stability',stages),('files',allfiles)]:
   emit(out/('dual_'+nm+'.csv'),v)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('phase',choices=['scan','val','summary'])
 p.add_argument('analysis',type=Path)
 p.add_argument('--models',nargs='+',choices=MODELS,default=MODELS)
 p.add_argument('--tasks',nargs='+',choices=TASKS,default=TASKS)
 p.add_argument('--scripts',type=Path)
 p.add_argument('--output',type=Path)
 q=p.parse_args()
 if not __debug__:raise SystemExit('Assertions are required')
 if q.phase=='summary':assert q.output
 joined(q.analysis,q.scripts or q.analysis.parent/'scripts',q.output,q.phase,q.models,q.tasks)
