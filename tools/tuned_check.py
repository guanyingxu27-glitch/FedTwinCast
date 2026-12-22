"""Check the fixed server optimizer menu, its selection receipts, end-to-end training and matched comparisons."""
from verify import *
from collections import defaultdict
PRIOR=[0,.004,.004,.012,.008,.012,.016]
def verify_menu(root,scripts,ref,x,t,k,grid,phase):
 family=root/'tuned_frame'/x/t
 u=js(ref.p);ps=ref.hashcode('FRAME_PROTOCOL.txt')
 registered={};summary=[];n=0;times=[]
 for code in range(7):
  col=[]
  for sd in SEEDS:
   f=(family/'val'/f'{sd}_{code}.npz' if code else root/'single_frame'/x/t/'val'/f'{sd}.npz')
   if phase=='scan' and not f.with_suffix('.json').exists():continue
   j=js(f.with_suffix('.json'))
   assert (j['size'],j['task'],j['seed'],j['phase'],j['idx'])==(x,t,sd,'val',k)
   assert j['sha']==digest(f) and j['rate_lock']==digest(ref.p)
   if code:assert (j['plan'],j['rule'],j['rate'],j['receipt'])==(ps,code,PRIOR[code],'')
   assert all(ref.hashcode(key)==sig for key,sig in j['source'].items())
   z=readz(f);q=readz(ref.getfile('val',sd,'fedtwincast',k))
   assert all(np.array_equal(z[v],q[v]) for v in ['vy','readout','roster','ticks','sensitivity'])
   assert not {'tpred','test','train','tce','ty'}.intersection(z)
   lr=PRIOR[code] or float(q['rates'][0])
   np.testing.assert_allclose(z['rates'],lr*fractions(360,False),rtol=3.e-14,atol=0)
   scorecheck(z['vy'],z['vpred'],z['valid'],SPEC[t][0])
   assert np.array_equal(z['cost'][:,8],z['cost'][:,4]+np.arange(1,361)*19406-23*np.minimum(12,np.arange(1,361)))
   registered[f'{sd}_{code}']=j['sha']
   m=z['valid'].mean(0)
   grid.append(dict(model=x,task=t,index=code,rate=lr,seed=sd,accuracy=100*m[0],macro=100*m[1],loss=m[2],sha=j['sha']))
   n+=1;col.append(z['valid'])
  if col:summary.append(np.asarray(col).mean(axis=(0,1)))
 if phase=='scan':
  print('checked',x,t,n,'/42')
  return
 assert n==42 and len(summary)==7
 sel=js(family/'selection.json')
 assert sel['plan']==ps and sel['lock']==digest(ref.p)
 assert sel['files']==registered and np.array_equal(sel['scores'],summary)
 best=int(np.argmax(np.asarray(summary)[:,0]));assert sel['choice']==best
 assert sel['cost']==int(z['cost'][-1,8])
 print(x,t,n,'choice',best,'validation',summary[0][0],summary[best][0],flush=True)
 return best
def joined(root,scripts,out,phase,models,tasks):
 methods=['fedtwincast','right','avg','ffa','flex','rot','fedex','fedotab','fedsb','low','single']
 name='fedtwincast'
 control=js(root/'rank_choice.json')
 packet=control['bytes'];fmt=control['scheme']
 assert packet==fmt['k']*(128+256*fmt['bits']) and len(control['records'])==72
 assert packet==2560 and fmt['bits']==2 and fmt['k']==4
 packet=2*32*2+2*2048*2//8+2*8*2
 assert packet==1184 and padded(packet)==1240
 sig=digest(root/'rank_choice.json')
 result=[];lines=[];summary=[];paired=[];stages=[];allfiles=[]
 allgrid=[]
 full=phase=='summary'
 for x,t in itertools.product(models,tasks):
  ref=Trial(root,scripts,x,t)
  lock=js(ref.p);idx=lock['choice'][name]
  best=verify_menu(root,scripts,ref,x,t,idx,allgrid,phase)
  if phase=='scan':continue
  vals=[];vtests=[];means=[];prefix=dict(model=x,task=t)
  values=defaultdict(list)
  for sd in SEEDS:
   folders=root/'tuned_frame'/x/t
   valfile=(folders/'val'/f'{sd}_{best}.npz' if best else root/'single_frame'/x/t/'val'/f'{sd}.npz')
   if phase=='scan' and not valfile.with_suffix('.json').exists():continue
   raw={}
   pilot=ref.getfile('val',sd,name,idx)
   assert lock['files'][pilot.name]==digest(pilot)
   q=readz(pilot)
   for part in (['val','held'] if full else ['val']):
    p=valfile if part=='val' else folders/part/(str(sd)+'.npz')
    j=js(p.with_suffix('.json'));d=readz(p)
    assert j['sha']==digest(p) and j['seed']==sd and j['phase']==part and j['size']==x and j['task']==t
    assert j['idx']==idx and j['choice']==sig and j['rate_lock']==digest(ref.p)
    assert all(ref.hashcode(k)==v for k,v in j['source'].items())
    assert all(np.array_equal(q[k],d[k]) for k in ['roster','readout','sensitivity','vy'])
    np.testing.assert_allclose(d['rates'],(PRIOR[best] or q['rates'][0])*fractions(360,False),rtol=3.e-14,atol=0)
    if part=='held':
     assert j['rule']==best and j['receipt']==digest(folders/'selection.json') and j['plan']==ref.hashcode('FRAME_PROTOCOL.txt')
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
   for nm in ['tuned']+methods:
    if nm=='tuned':a=d
    else:
     alt=(root/'lowlift'/x/t/'held'/f'{sd}.npz')if nm=='low' else (root/'single_frame'/x/t/'held'/f'{sd}.npz') if nm=='single' else ref.getfile('held',sd,nm,lock['choice'][nm])
     assert digest(alt)==js(alt.with_suffix('.json'))['sha']
     a=readz(alt)
     for k in ['ticks','readout','roster','vy','ty']:assert np.array_equal(a[k],d[k]),k
     assert np.array_equal(a['tpred'][0],d['tpred'][0])
     scorecheck(a['ty'],a['tpred'],a['test'],SPEC[t][0])
     if nm=='single' and best==0:
      for key in ('wire','uplink','cost','tpred','valid'):assert np.array_equal(a[key],d[key])
    # Common units throughout: pp, cross-entropy per example and bytes.
    stats=np.column_stack([100*a['test'][:,0],100*a['test'][:,1],a['test'][:,2],a['train'][:,2],100*a['valid'][:,0],a['valid'][:,2],np.vstack([[a['cost'][0,4],0,0,0,a['cost'][0,4]],a['cost'][ck[1:]-1,4:]])])
    values[nm].append(stats)
    result.append(dict(**prefix,seed=sd,method=nm,accuracy=stats[-1,0],f1=stats[-1,1],ce=stats[-1,2],train_ce=stats[-1,3],
       valid=stats[-1,4],init=int(stats[-1,6]),upload=int(stats[-1,7]),down=int(stats[-1,8]),feedback=int(stats[-1,9]),total=int(stats[-1,10]),
       fraction=100*np.mean(c[:,4]/r) if nm=='tuned' else '',residual=100*np.mean(c[:,2]/r) if nm=='tuned' else ''))
   vals.append(d['valid']);vtests.append(d['test'])
  if full:
   for m in values:
    values[m]=np.stack(values[m]);assert values[m].shape==(6,66,11)
   for m,panel in values.items():
    col=['test_acc','test_f1','test_ce','train_ce','val_acc','val_ce','init','upload','down','ack','total']
    change=values['tuned']-panel
    for i,h in enumerate(ck):
     row=dict(**prefix,method=m,round=int(h))
     for ii,k in enumerate(col):
      put(row,k,panel[:,i,ii])
     for k,ix in [('acc',0),('ce',2),('bytes',10)]:put(row,'delta_'+k,change[:,i,ix])
     lines.append(row)
    if m!='tuned':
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
   ex=dict(**prefix,entry=entered or '',packet=packet,framed=padded(packet),idx=best,rate=float(d['rates'][0]))
   for ii,k in enumerate(col):put(ex,k,values['tuned'][:,-1,ii])
   summary.append(ex)
  print(x,t,phase,len([u for u in allfiles if u['model']==x and u['task']==t]),flush=True)
 if phase!='scan':emit(out/'tuned_validation.csv',allgrid)
 if full:
  for nm,v in [('summary',summary),('seeds',result),('steps',lines),('pairs',paired),('stability',stages),('files',allfiles)]:
   emit(out/('tuned_'+nm+'.csv'),v)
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
