"""Audit new-seed replications and compare with the fixed primary estimators."""
from paired_accuracy import *
METHOD_SET=NAMED+['right','avg','shaped','matched','shifted']
SCENARIOS={'guarded':.35}
COHORT=tuple(range(62201,62207))
assert len(SEEDS)==len(COHORT)==6 and not set(SEEDS).intersection(COHORT)
def trace(base,scripts,x,t,group,m,seed,matched):
 q=base/'analysis';p=q/'guard_seeds'/x/t/group/(m+'_'+str(seed)+'.npz')
 if not p.with_suffix('.json').is_file():return None
 r=js(p.with_suffix('.json'))
 assert r['plan']==digest(scripts/'GUARDED.txt') and r['sha']==digest(p) and all(digest(scripts/k)==v for k,v in r['codes'].items())
 assert (r['size'],r['task'],r['assignment'],r['method'],r['seed'])==(x,t,group,m,seed)
 selection=q/'shared_range'/x/t/'selection.json'
 lock=js(selection)
 assert r['confirm']==digest(selection) and lock['primary']==digest(q/'triallock'/x/(t+'.json'))
 prep=p.parent.parent/'setup'/(str(seed)+'.json')
 prior=SEEDS[COHORT.index(seed)]
 assert digest(prep)==r['preparation']
 stamp=js(prep)
 reg=js(p.parent.parent/'schedules'/(str(seed)+'.json'))
 assert reg['roster']==r['roster'] and reg['training']==digest(scripts/'guard_train.py')
 assert (reg['seed'],reg['task'],reg['model'])==(seed,t,x)
 assert digest(selection)==reg['selection']
 assert reg['setup']==digest(prep) and reg['plan']==r['plan']
 assert stamp['primary']==lock['primary'] and stamp['selection']==digest(selection) and stamp['code']==r['codes']
 assert stamp['plan']==r['plan'] and (stamp['size'],stamp['task'],stamp['seed'])==(x,t,seed)
 for k,ext in [('dev',''),('test','_held')]:
  input_file=q/'readout'/x/t/(str(seed)+ext+'.json')
  assert digest(input_file)==stamp[k]
  ck=js(input_file)
  assert ck['held']==bool(ext) and int(ck['seed'])==seed and ck['source']==digest(scripts/'mview.py')
  if ext:assert ck['lock']==lock['primary']
 special=m in ('shaped','matched','shifted')
 selector=js(scripts/'guard_choice.json')
 assert selector['advance'] and selector['selected']==js(scripts/'pick_orientation.json')['selected']
 assert selector['source']==digest(scripts/'pick_orientation.json') and selector['fit']==digest(scripts/'guard_train.py')
 origop='T00'if (x,t)==('q30','banking')else 'T02'
 key={'shaped':origop,'matched':'T0'+selector['selected'][-1],'shifted':selector['selected']}.get(m,'')
 if special:
  ref=q/'packetshape'/x/t/'shaped/held'/(str(prior)+'.npz')
  assert r['rate']==(.004,.008,.012)[int(key[2])]
 else:
  i=lock['choice'][m];assert r['rate']==lock['rates'][m][i]
  ref=q/('paired' if i<7 else 'shared_range')/x/t/'held'/f'{m}_{prior}_{i}.npz'
 assert digest(ref)==js(ref.with_suffix('.json'))['sha']
 z=readz(p)
 orig=readz(ref,['vy','ty','test','rates','roster','cost','readout','ticks']+([] if special else ['active','owner']))
 assert r['roster']==str(z['roster']) and z['roster']!=orig['roster']
 if special:
  assert str(z['operator'])==key
  assert len(z['wire'])==len(z['uplink'])==360
  assert np.array_equal(z['cost'][:,5],8*padded(2560)*np.arange(1,361))
  np.testing.assert_allclose(z['rates']/r['rate'],orig['rates']/orig['rates'][0],rtol=1e-12)
  for k in ('tpred','vpred','test','valid','train','rates','wire','server','uplink'):
   assert np.array_equal(matched.setdefault((seed,key,k),z[k]),z[k]),(k,seed,key,x,t)
 else:assert np.array_equal(z['rates'],orig['rates'])
 for k in ('vy','ty','ticks'):
  assert np.array_equal(z[k],orig[k]),(k,x,t,m,seed)
 assert str(z['readout'])==ck['shared'] and np.array_equal(z['tpred'][0],matched.setdefault((seed,'initial'),z['tpred'][0]))
 assert np.all(z['cost'][:,4:8].sum(1)==z['cost'][:,8])
 prefix=np.vstack([np.zeros((1,9),dtype=np.int64),z['cont'][:-1]])
 assert np.array_equal(z['cost'],prefix.cumsum(0)+z['final'])
 if m!='fedotab':assert np.array_equal(z['cost'],orig['cost'])
 else:
  assert np.array_equal(z['cost'][:,[0,1,3,4,5,7]],orig['cost'][:,[0,1,3,4,5,7]])
  a=(1536 if x=='q15' else 2048)*32*4;b=2048*32*4
  assert z['fits'].shape[0]==359 and np.all(z['fits'][:,:2].sum(1)==24)
  assert np.array_equal(z['cont'][:-1,6],z['fits'][:,:2]@np.array([padded(a),padded(b)]))
  assert np.all(z['final'][:,6]==padded(8*(a+b)))
 assert z['test'].shape[0]==66 and z['train'].shape[0]==66
 assert np.array_equal(z['owner'],np.random.default_rng(88491+seed).permutation(64)%24)
 for k in ('owner','active','batches','frequency','shards','ty','vy','readout','roster'):
  assert np.array_equal(matched.setdefault((seed,k),z[k]),z[k]),k
 freq=z['frequency'];k,n,nv,nt=SPEC[t]
 assert freq.shape==(24,k) and freq.min()>=0 and freq.sum()==n and freq.sum(1).min()>=8
 ids=z['shards'];live=ids[ids>=0]
 assert len(live)==n and np.array_equal(np.unique(live),np.arange(64))
 counts=np.bincount(z['owner'][live])
 assert np.array_equal(counts,freq.sum(1))
 teams=z['active'];draws=z['batches']
 assert teams.shape==(360,8) and draws.shape==(360,2,8,8)
 assert np.all(np.sort(teams.reshape(-1,24),axis=-1)==np.arange(24))
 assert ids[draws].min()>=0 and np.all(z['owner'][ids[draws]]==teams[:,None,:,None])
 assert np.all(np.diff(np.sort(draws,axis=-1),axis=-1)>0)
 if (seed,'recalculated') not in matched:
  rng=np.random.default_rng(88491+seed)
  owner=rng.permutation(64)%24
  participants=np.full(len(ids),-1,dtype='i8')
  participants[ids>=0]=owner[ids[ids>=0]]
  examples=[np.flatnonzero(participants==i)for i in range(24)]
  for j in range(0,360,24):
   clients=np.stack([rng.permutation(24)for _ in range(8)]).reshape(24,8)
   assert np.array_equal(teams[j:j+24],clients)
   batches=np.array([[[rng.choice(examples[u],8,replace=False) for u in team]for _ in range(2)] for team in clients])
   assert np.array_equal(draws[j:j+24],batches)
  matched[seed,'recalculated']=True
 tv=.5*np.abs(freq/counts[:,None]-freq.sum(0)/n).sum(1)
 assert z['tpred'].shape==(66,nt) and z['vpred'].shape==(66,nv)
 assert np.array_equal(z['ticks'],tickset(360))
 for i in ('t','v'):scorecheck(z[i+'y'],z[i+'pred'],z['test' if i=='t' else 'valid'],k)
 scorecheck(z['ty'],z['tpred'][-1],z['test'][-1],k,z['tce'])
 row=dict(assignment=group,alpha=SCENARIOS[group],model=x,task=t,method=m,operator=key,seed=seed,rate=r['rate'],
    tv=float(tv.mean()),n_min=int(min(counts)),n_max=int(max(counts)),acc=100*z['test'][-1,0],f1=100*z['test'][-1,1],
    ce=z['test'][-1,2],train_ce=z['train'][-1,2],total=z['cost'][-1,8],sha=r['sha'],ref=digest(ref),setup=digest(prep),readout=str(z['readout']),roster=r['roster'])
 return row,(z['ty']==z['tpred'][-1]).astype('i1'),z['valid']
def report(args):
 rows=[];summary=[];gaps=[]
 for x,t in itertools.product(MODELS,TASKS):
  for g in SCENARIOS:
   group=dict(assignment=g,alpha=SCENARIOS[g],model=x,task=t)
   same={};hits=[];stats=[];amount=0
   for m in METHOD_SET:
    h=[];a=[];v=[];tot=[]
    for sd in COHORT:
     result=trace(args.root,args.scripts,x,t,g,m,sd,same)
     if result is None:
      assert args.scan,(x,t,g,m,sd)
      continue
     r,p,va=result;rows.append(r);v.append(va);amount+=1
     h.append(p);a.append([r[k]for k in ['acc','f1','ce']]);tot.append(r['total'])
    if args.scan:continue
    rec=dict(**group,method=m,operator=r['operator'],tv=np.mean([z['tv']for z in rows[-6:]]),rate=r['rate'],total=np.mean(tot))
    a=np.asarray(a)
    for i,name in enumerate(['acc','f1','ce']):put(rec,name,a[:,i])
    rec['stable']=stability(tickset(360),np.array(v),t)[1] or ''
    summary.append(rec);hits.append(h);stats.append(a)
   if args.scan:
    print(x,t,g,amount,'/66')
    continue
   pred=np.array(hits);num=np.array(stats);s=num.mean(1);boot=mixed(pred)
   for scope,peers in [('six',NAMED),('all',NAMED+['right','avg']),('reference',['shaped']),('matched',['matched'])]:
    ids=[METHOD_SET.index(v)for v in peers]
    b=ids[int(s[ids,0].argmax())]
    gap=boot[-1]-boot[ids].max(0)
    diff=pred[-1]-pred[b]
    pair=dict(**group,scope=scope,variant='shifted',operator=rec['operator'],ref=METHOD_SET[b],tv=rec['tv'],acc=s[-1,0],acc_best=s[b,0],
      margin=s[-1,0]-s[b,0],f1_gap=s[-1,1]-max(s[ids,1]),loss_gap=s[-1,2]-min(s[ids,2]),
      better=int((diff>0).sum()),worse=int((diff<0).sum()),ahead=int((num[-1,:,0]>num[ids,:,0].max(0)).sum()))
    pair['lower'],pair['upper']=np.percentile(gap,[2.5,97.5])
    pair['joint_lower'],pair['joint_upper']=np.percentile(gap,[2.5/6,100.-2.5/6])
    assert np.isclose(diff.mean()*100.,pair['margin'])
    gaps.append(pair)
    if scope=='six':print(x,t,g,pair['ref'],*[round(pair[name],4)for name in ['acc','margin','lower','upper','f1_gap','loss_gap']])
 if not args.scan:
  for k,v,n in [('seeds',rows,396),('scores',summary,66),('envelope',gaps,24)]:
   assert len(v)==n
   emit(args.output/('guard_'+k+'.csv'),v)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('root',type=Path)
 p.add_argument('--scripts',required=True,type=Path)
 p.add_argument('--output',required=True,type=Path)
 p.add_argument('--scan',action='store_true')
 assert __debug__
 report(p.parse_args())
