"""Independent aggregation of the paired 360-release wireless benchmark.
Round indices in output start at 1 (0 is initialization). Use supplied seed-level bootstrap.
Raw harm counts and balanced task metrics deliberately have different sampling units.
"""
from verify import *
import collections,sys
parser=argparse.ArgumentParser()
parser.add_argument("conv",type=Path,help="Run's conv360 folder containing scripts and analysis")
parser.add_argument("--arm",choices=("original","shared","low","shaped"),required=True)
parser.add_argument("--scan",action="store_true",help="Audit every completed trial even if the panel is not complete")
parser.add_argument("--scripts",type=Path)
parser.add_argument("--output",type=Path)
parser.add_argument("--models",choices=MODELS,nargs='+',default=MODELS)
parser.add_argument("--tasks",choices=TASKS,nargs='+',default=TASKS)
args=parser.parse_args()
if not __debug__:raise SystemExit("Do not disable assertions")
RAW=args.conv
S=args.scripts or RAW/"scripts"
PSHA=digest(S/'protocol.json')
SHAPED=args.arm=='shaped'
LOW=args.arm in ('low','shaped')
SHARED=args.arm!='original'
if not args.scan:assert args.output is not None
def trace(x,t):return (RAW/('analysis/shaped_radio' if SHAPED else 'analysis/low_radio' if LOW else 'analysis/view_radio')/x/t if SHARED else RAW/'wire'/x/t/'transfer')
def compare_grid(x,t,seed,ix):
 if SHARED:
  return RAW/'analysis'/'paired'/x/t/'held'/f'fedtwincast_{seed}_{ix}.npz'
 return RAW/'runs'/x/t/'select'/f'fedtwincast_{seed}_{ix}.npz'
rules=['baseline','mean','full','singleton','fedtwincast']
mfile=RAW/'analysis/masks360.npz'
assert digest(mfile)=='899234e5537f16aff6fd04b9ce2ef74d2a8fd32eb28af55c03182dec45d5b33b'
mask=readz(mfile)
mul=1<<np.arange(10)
allobs=mask['observed'].astype('i4')
assert allobs.shape==(15,24,360,10)
packed=allobs@mul
assert (np.diff(mask['starts'])>=10).all() and np.unique(mask['ids']).size==360
assert np.array_equal(packed[:,:,:13].transpose(0,2,1),mask['history'])
groups=np.zeros((15,24,360),dtype='i4')
groups[:,:,1:]=np.max(allobs[:,:,:-1]*(np.arange(10)+1),-1)
past=np.zeros_like(groups)
past[:,:,1:]=(np.cumsum(packed[:,:,:-1]!=0,axis=2)>0)
groups[(past==1)&(groups==0)]=11
groups=groups.transpose(0,2,1)
weights=np.array([.25/(mask['hardware']==tag).sum() for tag in mask['hardware']])
assert abs(weights.sum()-1)<1e-12 and len(set(mask['hardware']))==4
def owners(nt):
 # Held assigns a permutation, round-robin, and drops padded requests after inference.
 order=np.random.default_rng(1789).permutation(nt)
 owners=np.empty(nt,'i4');owners[order]=np.arange(nt)%24
 assert min(np.bincount(owners))>=nt//24
 return owners
def check(p,trial=False):
 q=readz(p);meta=js(p.with_suffix('.json'))
 model,t=str(q['model']),str(q['task']);seed=int(q['seed']);k=int(q['panel'])
 assert model in MODELS and t in TASKS and 0<=k<15 and seed in SEEDS
 mode='shaped_radio' if SHAPED else 'low_radio' if LOW else 'view_radio' if SHARED else 'transfer'
 assert meta['rounds']==360 and meta['size']==model and meta['task']==t and meta['seed']==seed and meta['panel']==k
 assert meta['phase']==mode and q['mode']==mode
 assert meta['sha']==digest(p) and meta['script']==digest(S/('shaperadio.py' if SHAPED else 'lowradio.py' if LOW else 'viewradio.py' if SHARED else 'transfer.py')) and meta['mask_source']==digest(mfile)
 assert meta['protocol']==PSHA
 assert np.array_equal(q['ticks'],tickset(360)) and list(q['method'])==rules and q['hardware']==mask['hardware'][k]
 assert np.array_equal(q['feedback'],mask['feedback'][k]) and q['feedback'].max()<=1152
 assert np.array_equal(q['target'][:,0],q['target'][:,1]) and q['target'].shape==(360,2) and np.min(np.char.str_len(q['target']))==64
 assert np.all(q['unresolved']==0)
 assert q['wire'].shape==(360,5) and q['on'].shape==(360,5,12)
 assert not np.any(q['on'][:13]) and not np.any(q['on'][:,0])
 assert not np.any(q['wire'][:13]!=q['wire'][:13,:1])
 lockfile=RAW/'analysis/triallock'/model/(t+'.json') if SHARED else RAW/'locks'/(model+'_'+t+'.json')
 ix=js(lockfile)['choice' if SHARED else 'picks']['fedtwincast']
 assert meta['rate_lock']==digest(lockfile)
 if SHAPED:
  soft=0 if (model,t)==('q30','banking') else 1
  assert meta['idx']==soft==int(q['idx']) and meta['rule']=='soft'+str(soft) and meta['rate']==(.004,.012)[soft]
 else:assert meta['idx']==ix==int(q['idx'])
 ref=compare_grid(model,t,seed,ix)
 val=(RAW/'analysis'/'paired'/model/t/'val'/ref.name) if SHARED else ref
 assert js(lockfile)['files'][val.name]==digest(val)
 assert js(ref.with_suffix('.json'))['sha']==digest(ref)
 grid=readz(ref,['active','rates','roster','vy'])
 assert all(np.array_equal(grid[a],q[b]) for a,b in [('active','active'),('roster','roster'),('vy','vy')])
 if not SHAPED:assert np.array_equal(grid['rates'],q['lr'])
 if LOW:
  first=RAW/'analysis/lowlift'/model/t/'held'/(str(seed)+'.npz')
  if SHAPED:first=RAW/'analysis/packetshape'/model/t/'shaped'/'held'/(str(seed)+'.npz')
  meta_file=js(first.with_suffix('.json'))
  if SHAPED:assert meta_file['arm']=='shaped' and meta_file['rate']==meta['rate'] and meta_file['rule']==meta['rule']
  assert digest(first)==meta['reference']==meta_file['sha']
  assert meta['choice']==meta_file['choice']==digest(RAW/'analysis/rank_choice.json')
  assert meta_file['source']==meta['source'] and all(digest(S/f)==v for f,v in meta['source'].items())
  g=readz(first,['payload_bytes','rates','roster','uplink','server'])
  assert int(g['payload_bytes'])==int(q['payload_bytes'])==2560
  assert np.array_equal(g['rates'],q['lr']) and g['roster']==q['roster']
  assert g['uplink'][0]==q['uplink'][0] and g['server'][0]==q['target'][0,0]
  assert q['uplink'].shape==(360,) and np.min(np.char.str_len(q['uplink']))==64
  assert q['energy'].shape==(360,5) and np.isfinite(q['energy']).all()
 kcls,_,nv,nt=SPEC[t]
 assert q['tpred'].shape==(66,2,nt) and q['vpred'].shape==(66,2,nv)
 scorecheck(q['ty'],q['tpred'],q['test'],kcls);scorecheck(q['vy'],q['vpred'],q['valid'],kcls)
 assert np.array_equal(q['tpred'][-1],q['last'][[0,4]])
 ind=np.where(q['ticks']<14)[0]
 assert np.array_equal(q['test'][ind,0],q['test'][ind,1])
 z=q['loss']
 assert z.shape==(360,5,24) and np.isfinite(z).all() and z.min()>=0
 changes=z-z[:,0:1]
 # Separately rebuild the group on every receiver, then intersect the selected packets with each arrival.
 arrived=(q['on'][np.arange(360)[:,None,None],np.arange(5)[None,:,None],groups[k][:,None,:]] & packed[k].T[:,None,:])>0
 assert not np.any(changes[~arrived]) and not np.any(changes[:13])
 assert np.max(changes[:,4])<=0.
 changes=changes[13:];loss=z[13:];arrived=arrived[13:]
 assert changes.shape[0]==347
 # For all five decision rules the last-round task metrics are reconstructed from labels.
 ta,tf=scores(q['ty'],q['last'],kcls)
 owner=owners(nt)
 correct=(q['last']==q['ty']).astype('i4')
 byclient=np.stack([np.bincount(owner,weights=row,minlength=24) for row in correct])
 stale=(changes[-1]==0)&~arrived[-1]
 assert np.all((byclient-byclient[:1])[stale]==0)
 items=dict(model=model,task=t,seed=seed,link=k,hardware=q['hardware'].item())
 raw=[]
 for r,m in enumerate(rules):
  vals=changes[:,r]
  raw.append(dict(**items,method=m,units=vals.size,better=int((vals<0).sum()),worse=int((vals>0).sum()),equal=int((vals==0).sum()),received_change=int(arrived[:,r].sum()),
     mean_error=float(loss[:,r].mean()),delta=float(vals.mean()),peak=float(vals.max()),positive_sum=float(vals[vals>0].sum()),acc=ta[r]*100,macro=tf[r]*100,
     last_better=int((vals[-1]<0).sum()),last_worse=int((vals[-1]>0).sum()),last_accuracy_drop=int(np.sum((vals[-1]<0)&(byclient[r]<byclient[0]))),
     changed_rounds=int(np.sum(q['on'][13:,r].any(1))),feedback_B=int(q['feedback'].sum()),seconds=meta['seconds'],sha=meta['sha']))
 metrics=np.stack([ta*100,tf*100,loss.mean((0,2)),changes.mean((0,2)),(changes>0).mean((0,2))*100,(changes<0).mean((0,2))*100],axis=1)
 paths=[]
 cumulative=changes.cumsum(0)
 ever_up=np.maximum.accumulate(changes>0,axis=0)
 ever_down=np.maximum.accumulate(changes<0,axis=0)
 assert not ever_up[:,4].any() and not ever_up[:,0].any() and not ever_down[:,0].any()
 assert (cumulative[:,4]<=0).all() and (cumulative[:,0]==0).all()
 for r,rule in enumerate(rules):
  for c in range(24):
   v=changes[:,r,c];total=cumulative[-1,r,c]
   first=np.flatnonzero(v>0)
   paths.append(dict(**items,method=rule,receiver=c,units=len(v),better=int((v<0).sum()),worse=int((v>0).sum()),
    first_harm=(14+int(first[0])) if len(first) else '',peak=float(v.max()),mean=float(v.mean()),cumulative=float(total),
    net_worse=int(total>0),ever_harm=int(ever_up[-1,r,c]),ever_benefit=int(ever_down[-1,r,c])))
 counts=np.stack([(changes>0).sum(2),(changes<0).sum(2),(changes==0).sum(2),arrived.sum(2),ever_up.sum(2),ever_down.sum(2),(cumulative>0).sum(2)],axis=-1)
 assert (counts[:,:,0]+counts[:,:,1]<=counts[:,:,3]).all()
 return raw,metrics,counts,q['test'],q['valid'],np.stack([changes.mean(2),loss.mean(2)],axis=-1),paths


def collect():
 files=[];receivers=[];metrics=[];curves=[];byseed=[];rounds=[];test_tail=[]
 for x,t in itertools.product(args.models,args.tasks):
  series=[];obs=np.zeros((347,5,7),dtype='i8');ests=[];gauges=[];means=[];by=[]
  for sd in SEEDS:
   a=[];b=[];e=[];f=[]
   for k in range(15):
    p=trace(x,t)/f's{sd}_p{k:02d}.npz'
    z,m,c,u,v,y,r0=check(p);receivers.extend(r0)
    files.extend(z);by.extend(z);a.append(m);obs+=c;b.append(u);e.append(v);f.append(y)
   series.append(np.tensordot(weights,np.stack(a),axes=1))
   ests.append(np.tensordot(weights,np.stack(b),axes=1))
   gauges.append(np.tensordot(weights,np.stack(e),axes=1))
   means.append(np.tensordot(weights,np.stack(f),axes=1))
  print('Checked',x,t,len(by)//5,flush=True)
  series=np.stack(series)
  ests=np.stack(ests);gauges=np.stack(gauges);means=np.stack(means)
  assert np.all(obs[:,:,:3].sum(2)==6*15*24)
  for r,m in enumerate(rules):
   tag=dict(model=x,task=t,method=m)
   pos,neg,same,hit,_,_,_=obs[:,r].sum(0)
   events=pos+neg+same
   assert events==6*15*24*347
   outcome=dict(**tag,total=events,paths=2160,ever_harm=obs[-1,r,4],ever_benefit=obs[-1,r,5],net_worse=obs[-1,r,6],improved=neg,harmed=pos,unchanged=same,changed_packets_received=hit,peak=max(j['peak'] for j in by if j['method']==m),
     last_improved=sum(j['last_better'] for j in by if j['method']==m),last_task_drops=sum(j['last_accuracy_drop'] for j in by if j['method']==m))
   fields=['acc','f1','error','delta','harm_pct','help_pct']
   for col,k in enumerate(fields):put(outcome,k,series[:,r,col])
   put(outcome,'acc_delta',series[:,r,0]-series[:,0,0]);put(outcome,'f1_delta',series[:,r,1]-series[:,0,1])
   put(outcome,'pct_reduced',-100*series[:,r,3]/series[:,0,2])
   metrics.append(outcome)
   for sn,seed in enumerate(SEEDS):
    byseed.append(dict(**tag,seed=seed,**dict(zip(fields,series[sn,r]))))
   assert np.array_equal(outcome['harmed'],sum(j['worse'] for j in by if j['method']==m))
   roll=np.cumsum(obs[:,r],axis=0)
   for k in range(347):
    vv=dict(**tag,round=14+k,harm=int(obs[k,r,0]),benefit=int(obs[k,r,1]),equal=int(obs[k,r,2]),cum_harm=roll[k,0],cum_benefit=roll[k,1],cum_equal=roll[k,2],paths=2160,ever_harm=obs[k,r,4],ever_benefit=obs[k,r,5],net_worse=obs[k,r,6])
    put(vv,'delta',means[:,k,r,0]);put(vv,'error',means[:,k,r,1])
    rounds.append(vv)
  for j,r in enumerate(tickset(360)):
   b0=dict(model=x,task=t,round=int(r))
   for dat,key in [(ests,'test'),(gauges,'validation')]:
    for m,kk in zip(['baseline','fedtwincast'],[0,1]):
     out=dict(**b0,split=key,method=m)
     for col,k in enumerate(['accuracy','macro','ce']):
      put(out,k,dat[:,j,kk,col]*(100 if col<2 else 1.))
     put(out,'accuracy_delta',(dat[:,j,kk,0]-dat[:,j,0,0])*100)
     put(out,'ce_delta',dat[:,j,kk,2]-dat[:,j,0,2])
     put(out,'macro_delta',(dat[:,j,kk,1]-dat[:,j,0,1])*100)
     if r<14 or not kk:assert all(out[p]==0 for p in ['ce_delta','macro_delta','accuracy_delta'])
     curves.append(out)
 channels=[]
 for m in rules:
  a=[j for j in metrics if j['method']==m]
  agg=dict(method=m,**{k:sum(int(j[k]) for j in a) for k in ('paths','ever_harm','ever_benefit','net_worse','total','improved','harmed','unchanged','changed_packets_received','last_improved','last_task_drops')},
                     worst=max(j['peak'] for j in a))
  assert agg['total']==6*15*347*24*len(args.models)*len(args.tasks)==sum(agg[k] for k in ('improved','harmed','unchanged'))
  assert agg['paths']==6*15*24*len(args.models)*len(args.tasks)
  subset=[q for q in receivers if q['method']==m]
  assert len(subset)==agg['paths'] and sum(q['worse'] for q in subset)==agg['harmed']
  assert sum(q['better'] for q in subset)==agg['improved']
  assert all(agg[k]==sum(q[k] for q in subset) for k in ['ever_harm','ever_benefit','net_worse'])
  channels.append(agg)
  print(m,[agg[k] for k in ('improved','harmed','last_improved','last_task_drops')])
 cumul=[]
 for m in rules:
  byround=collections.defaultdict(list)
  for j in rounds:
   if j['method']==m:byround[j['round']].append(j)
  for t,v in sorted(byround.items()):
   assert len(v)==len(args.models)*len(args.tasks)
   vals={k:sum(int(j[k]) for j in v) for k in ('paths','ever_harm','ever_benefit','net_worse','harm','benefit','equal','cum_harm','cum_benefit','cum_equal')}
   cumul.append(dict(method=m,round=t,**vals,ever_pct=100*vals['ever_harm']/vals['paths'],ever_help_pct=100*vals['ever_benefit']/vals['paths'],net_pct=100*vals['net_worse']/vals['paths'],units=sum(vals[k] for k in ('cum_harm','cum_benefit','cum_equal'))))
 for k,vals in [('radio_paths',receivers),('radio_units',files),('radio_seeds',byseed),('radio_metrics',metrics),('radio_curves',curves),('radio_releases',rounds),('radio_methods',channels),('radio_total',cumul)]:
  emit(args.output/(args.arm+'_'+k+'.csv'),vals)
if __name__=='__main__':
 if args.scan:
  for model,t in itertools.product(args.models,args.tasks):
   files=sorted(trace(model,t).glob('s*_p*.json'));tot=[0,0,0]
   for r in files:
    result=check(r.with_suffix('.npz'))
    tot[0]+=int(result[0][-1]['units']);tot[1]+=int(result[0][-1]['better']);tot[2]+=int(result[0][-1]['worse'])
   print(model,t,len(files),tot,flush=True)
 else:collect()
