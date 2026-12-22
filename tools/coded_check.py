"""Independent audit of Fed-SB with a systematic RS erasure layer.
The radio control and fallback policy are our implementations, not Fed-SB claims.
Compare on the same link masks, not across model-specific error coordinates.
"""
from verify import *
import collections
parser=argparse.ArgumentParser()
parser.add_argument("conv",type=Path)
parser.add_argument("--arm",choices=("original","shared"),required=True)
parser.add_argument("--scan",action="store_true")
parser.add_argument("--scripts",type=Path)
parser.add_argument("--output",type=Path)
parser.add_argument("--models",choices=MODELS,nargs='+',default=MODELS)
parser.add_argument("--tasks",choices=TASKS,nargs='+',default=TASKS)
parser.add_argument("--compare",choices=['none','standard','low','shaped'],default='standard')
args=parser.parse_args()
if not __debug__:raise SystemExit('Run without -O')
RAW=args.conv
S=args.scripts or RAW/"scripts"
mode=args.arm
shared=mode=='shared'
if args.compare in ['low','shaped']:assert shared
fixed=RAW/'analysis'/'sb_wire'/mode
mf=RAW/'analysis/masks360.npz'
mh=digest(mf)
assert mh=='899234e5537f16aff6fd04b9ce2ef74d2a8fd32eb28af55c03182dec45d5b33b'
mask=readz(mf)
hw=mask['hardware']
w=np.array([.25/np.sum(hw==a) for a in hw])
assert abs(w.sum()-1)<1.e-12 and len(set(hw))==4
tags={name:digest(S/name) for name in ['viewtrain.py','viewmodel.py','train.py','viewradio.py','sbframe.py','sbwire.py','mview.py','readout.json','protocol.json']}
ticks=tickset(360)
numeric=[]
def audit(x,t,sd):
 lockfile=RAW/'analysis/triallock'/x/(t+'.json') if shared else RAW/'locks'/(x+'_'+t+'.json')
 folder=fixed/x/t
 exists=list(folder.glob(f's{sd}_p*_k*.json'))
 if args.scan and not exists:return None
 cfg=js(lockfile)
 ix=int(cfg['choice' if shared else 'picks']['fedsb'])
 root=RAW/'analysis/paired'/x/t/'val' if shared else RAW/'runs'/x/t/'select'
 ref=root/f'fedsb_{sd}_{ix}.npz'
 rh=digest(ref)
 assert cfg['files'][ref.name]==rh
 r=readz(ref)
 if shared:
  # Compact validation traces retain the participant/batch digest only.
  # Recover the exact participant list, and bind it to that digest.
  src=RAW/'runs'/x/t/'select'/f'right_{sd}_0.npz'
  assert js(src.with_suffix('.json'))['sha']==digest(src)
  ids=readz(src,['owner','active','batches','roster'])
  assert ids['roster']==r['roster']==bytesum(ids['owner'].tobytes()+ids['active'].tobytes()+ids['batches'].astype('i8').tobytes())
  r['active']=ids['active']
 sig=digest(lockfile)
 def check(p,k):
  name=folder/f's{sd}_p{p:02d}_k{k}.npz'
  j=js(name.with_suffix('.json'))
  assert j['scripts']==tags and j['sha']==digest(name) and j['lock']==sig and j['reference']==rh and j['masks']==mh
  d=readz(name)
  for a,b in [('seed',sd),('size',x),('task',t),('arm',mode),('k',k),('panel',p)]:
   assert j[a]==b and d[a]==b
  assert d['idx']==ix and np.array_equal(d['ticks'],ticks)
  for a in ['active','rates','roster','vy']:assert np.array_equal(d[a],r[a])
  if shared:assert d['readout']==r['readout'] and d['basis']==r['basis_sha']
  else:assert d['readout']=='plain'
  assert d['server'][0]==r['server'][0]
  for a in ['wire','server','cache']:
   assert d[a].shape==(360,) and np.all(np.char.str_len(d[a])==64)
  ok=mask['observed'][p].sum(-1).T>=k if p>=0 else np.ones((360,24),'?')
  assert np.array_equal(ok,d['updated'])
  none=np.flatnonzero(~ok.any(1))
  none=none[none>0]
  assert np.array_equal(d['cache'][none],d['cache'][none-1])
  u=r['cont'].copy()
  assert u.shape==(360,9) and (u[:,1]==32768).all() and (u[:,5]==34560).all()
  assert (u[:,2]==4096).all() and (u[:,6]==4320).all() and (u[:,[3,7]]==0).all()
  u[:,2]=10*683;u[:,6]=10*(683+56);u[:,8]=u[:,4:8].sum(1)
  assert np.array_equal(d['cost'],np.cumsum(u,axis=0))
  assert d['cost'][-1,8]==d['cost'][-1,4]+360*41950
  c,_,nv,nt=SPEC[t]
  assert d['vpred'].shape==(66,nv)
  scorecheck(d['vy'],d['vpred'],d['valid'],c)
  if p<0:
   assert k==6 and np.array_equal(r['server'],d['server']) and 'test' not in d
   a=np.searchsorted(ticks,r['ticks'])
   assert np.array_equal(ticks[a],r['ticks'])
   changes=np.sum(r['vpred']!=d['vpred'][a])
   diff=np.max(abs(r['valid'][:,2]-d['valid'][a,2]))
   # 2-D and batched 3-D evaluation do not implement the same FP reduction.
   # Track ALL differences, also in validation argmax; server hashes must match exactly.
   assert diff<1.e-5,(x,t,sd,changes,diff)
   numeric.append(dict(model=x,task=t,seed=sd,matching_server_updates=360,validation_predictions=r['vpred'].size,
     differing_argmax=int(changes),max_abs_ce=float(diff),last_argmax_changes=int(np.sum(r['vpred'][-1]!=d['vpred'][a[-1]])),
     locations=' '.join(str(r['ticks'][u])+'-'+str(v) for u,v in np.argwhere(r['vpred']!=d['vpred'][a]))))
  else:
   assert d['tpred'].shape==(66,nt)
   scorecheck(d['ty'],d['tpred'],d['test'],c)
   scorecheck(d['ty'],d['tpred'][-1],d['test'][-1],c,d['tce'])
   assert d['basis']==dry['basis'] and np.array_equal(d['vpred'][0],dry['vpred'][0])
  return d
 dry=check(-1,6)
 z=collections.defaultdict(dict)
 for p in range(15):
  if not args.scan and args.compare!='none':
   if shared:pf=RAW/'analysis'/('shaped_radio' if args.compare=='shaped' else 'low_radio' if args.compare=='low' else 'view_radio')/x/t
   else:pf=RAW/'wire'/x/t/'transfer'
   radio=pf/f's{sd}_p{p:02d}.npz'
   assert js(radio.with_suffix('.json'))['sha']==digest(radio)
   rq=readz(radio,['roster','active','ty','test','tpred','valid','ticks','feedback'])
   assert np.array_equal(rq['ticks'],ticks) and np.array_equal(rq['active'],r['active']) and rq['roster']==r['roster']
   assert np.array_equal(rq['feedback'],mask['feedback'][p])
   scorecheck(rq['ty'],rq['tpred'],rq['test'],SPEC[t][0])
  for k in [6,3]:
   if args.scan and not (folder/f's{sd}_p{p:02d}_k{k}.json').exists():continue
   d=check(p,k)
   vals=d['test'].copy();vals[:,:2]*=100
   if not args.scan and args.compare!='none':
    assert np.array_equal(rq['ty'],d['ty'])
    target=rq['test'][:,1].copy();target[:,:2]*=100
    vals=np.column_stack([vals,target-vals])
   z[k][p]=dict(scores=vals,recovery=d['updated'].mean(),total=int(d['cost'][-1,8]))
 return z
def collect():
 seeds=[];raw=[];avg=[];curves=[]
 coeff=['acc','f1','ce']
 if args.compare!='none':coeff+=['acc_diff','f1_diff','ce_diff']
 for x,t in itertools.product(args.models,args.tasks):
  vals={6:[],3:[]};counts=0
  for sd in SEEDS:
   z=audit(x,t,sd)
   if z is None:continue
   counts+=1+sum(len(s) for s in z.values())
   if args.scan:continue
   for k in [6,3]:
    assert set(z[k])==set(range(15))
    v=np.array([z[k][p]['scores'] for p in range(15)])
    y=np.einsum('p,pjk->jk',w,v)
    vals[k].append(y)
    entry=dict(model=x,task=t,seed=sd,k=k)
    rec=[]
    for p,r in sorted(z[k].items()):
     raw.append(dict(**entry,panel=p,hardware=hw[p],recovery=r['recovery'],total=r['total'],**dict(zip(coeff,r['scores'][-1]))))
     rec.append(r['recovery'])
    seeds.append(dict(**entry,recovery=w@rec,total=z[k][0]['total'],**dict(zip(coeff,y[-1]))))
  print(x,t,counts,'/ 186 runs verified')
  if args.scan:continue
  assert counts==186
  for k in [6,3]:
   a=np.array(vals[k])
   summary=ci(a)
   base=dict(model=x,task=t,k=k)
   for n,rr in enumerate(ticks):
    row=dict(**base,round=int(rr))
    for i,name in enumerate(coeff):
     row[name],row[name+'_lo'],row[name+'_hi']=[r[n,i] for r in summary]
    curves.append(row)
   final={**base,**curves[-1]}
   s=[r for r in seeds if all(r[name]==value for name,value in base.items())]
   assert len(s)==6
   for c in ['recovery','total']:put(final,c,[r[c] for r in s])
   avg.append(final)
 print('Dry run validation argmax differences / total',sum(r['differing_argmax'] for r in numeric),sum(r['validation_predictions'] for r in numeric))
 if args.scan:return
 for sn,rows in [('numeric',numeric),('panels',raw),('seeds',seeds),('curves',curves),('summary',avg)]:
  emit(args.output/('coded_'+mode+('_'+args.compare if args.compare!='standard' else '')+'_'+sn+'.csv'),rows)
if __name__=='__main__':collect()
