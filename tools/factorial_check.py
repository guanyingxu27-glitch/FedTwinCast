"""Matched 2x2x2 intervention checks and reporting. See FACTORIAL.txt."""
from paired_accuracy import *
import collections
AXES=('filter','upload','downlink')
CODES=[''.join(x)for x in itertools.product('01',repeat=3)]
def tag(c):return 'F'+c
def info(root,scripts,x,t,c,seed):
 archive=root/'analysis'
 old=archive/'packetshape'/x/t/('shaped' if c[0]=='1' else 'identity')/'held'/(str(seed)+'.npz')
 track=old if c[1:]=='11' else archive/'factorial'/x/t/c/(str(seed)+'.npz')
 meta=js(track.with_suffix('.json'))
 assert meta['size']==x and meta['task']==t and meta['seed']==seed and meta['phase']=='held'
 assert digest(track)==meta['sha'] and all(digest(scripts/k)==v for k,v in meta['source'].items())
 rate=.004 if (x,t)==('q30','banking') else .012
 assert meta['rate']==rate
 if old!=track:
  assert meta['cell']==c and meta['plan']==digest(scripts/'FACTORIAL.txt') and meta['reference']==digest(old)
 else:
  assert meta['arm']==('shaped' if c[0]=='1' else 'identity')
 z=readz(track)
 assert np.array_equal(tickset(360),z['ticks']) and np.isfinite(z['train']).all() and z['train'].shape==(66,3)
 assert z['server'].shape==z['uplink'].shape==(360,)
 assert np.min(np.char.str_len(z['server']))==np.min(np.char.str_len(z['uplink']))==64
 assert z['rates'][0]==rate and z['energy'].shape==(360,5) and np.isfinite(z['energy']).all()
 assert z['tpred'].shape==(66,SPEC[t][3]) and z['vpred'].shape==(66,SPEC[t][2])
 scorecheck(z['ty'],z['tpred'],z['test'],SPEC[t][0])
 scorecheck(z['vy'],z['vpred'],z['valid'],SPEC[t][0])
 scorecheck(z['ty'],z['tpred'][-1],z['test'][-1],SPEC[t][0],z['tce'])
 cost=z['cost'][:,4:]
 frame=(c[1]=='1');air=(c[2]=='1')
 expected=2560 if frame else 262144
 assert z['payload_bytes']==expected
 if not frame:assert not np.any(z['energy'][:,2])
 assert len(z['wire'])==(360 if air else 0)
 assert np.array_equal(cost[:,1],8*padded(expected)*np.arange(1,361))
 assert np.array_equal(cost[:,2],(8432 if air else padded(262144))*np.arange(1,361))
 assert np.array_equal(cost[:,4],cost[:,:4].sum(1))
 assert (cost[0,0]==cost[:,0]).all() and (cost[-1,3]==360*1054-12*23 if air else cost[-1,3]==0)
 return z,meta['sha']
def collect(args):
 out=args.output
 effects=[];scores=[];sources=[];curves=[]
 for x,t in itertools.product(MODELS,TASKS):
  tags=dict(model=x,task=t)
  if args.scan:
   for c in CODES:
    if c[1:]=='11':continue
    runs=sorted((args.root/'analysis/factorial'/x/t/c).glob('*.json'))
    for p in runs:info(args.root,args.scripts,x,t,c,int(p.stem))
    if runs:print(x,t,tag(c),len(runs))
   continue
  shifts=[100.,100.,1.]
  same={};deltas={};round0={};buffers={};costs={};by_cell={};start={}
  for c in CODES:
   entry=dict(**tags,cell=tag(c),opt=int(c[0]),up4=int(c[1]),ten=int(c[2]))
   stats=[];cost=[];ac=[];ce=[];dev=[];tr=[]
   for sd in SEEDS:
    z,sha=info(args.root,args.scripts,x,t,c,sd)
    for k in ['rates','ty','vy','roster','readout','sensitivity']:
     assert np.array_equal(same.setdefault((sd,k),z[k]),z[k])
    for k in ['test','valid','train','tpred','vpred']:
     assert np.array_equal(start.setdefault((sd,k),z[k][0]),z[k][0])
    assert z['uplink'][0]==buffers.setdefault((sd,c[1]),z['uplink'][0])
    assert z['server'][0]==round0.setdefault((sd,c[:2]),z['server'][0])
    assert np.array_equal(costs.setdefault((sd,c[1:]),z['cost']),z['cost'])
    met=z['test'][-1]*shifts
    b=z['cost'][-1,4:]
    sources.append(dict(**entry,seed=sd,sha=sha,rate=z['rates'][0],acc=met[0],f1=met[1],ce=met[2],init=b[0],up=b[1],down=b[2],ack=b[3],total=b[4]))
    stats.append(met);cost.append(b);ac.append(z['test']);ce.append(z['tpred'][-1]==z['ty']);dev.append(z['valid']);tr.append(z['train'])
   d=np.stack(stats);amount=np.stack(cost)
   assert len(same)==6*len(SEEDS)
   deltas[c]=np.stack(ce).astype('i1')
   by_cell[c]=(d,amount)
   tmean=np.array(ac).mean(0);vmean=np.asarray(dev).mean(0);rmean=np.asarray(tr).mean(0)
   windows,when=stability(z['ticks'],np.asarray(dev),t)
   f=dict(**entry,rate=z['rates'][0],stable=when or '')
   for a,k in enumerate(['acc','f1','ce']):put(f,k,d[:,a])
   for a,k in enumerate(['init','up','down','ack','total']):f[k]=amount[:,a].mean()
   scores.append(f)
   for j,tick in enumerate(z['ticks']):
    curves.append(dict(**entry,round=tick,test_acc=tmean[j,0]*100,test_ce=tmean[j,2],test_f1=tmean[j,1]*100,train_ce=rmean[j,2],val_acc=vmean[j,0]*100,val_ce=vmean[j,2]))
  mix=mixed(np.stack([deltas[c] for c in CODES]))
  for axis,k in enumerate(AXES):
   for bef in CODES:
    if bef[axis]!='0':continue
    aft=bef[:axis]+'1'+bef[axis+1:]
    q=by_cell[aft][0]-by_cell[bef][0]
    b=by_cell[aft][1]-by_cell[bef][1]
    hits=deltas[aft]-deltas[bef]
    assert np.allclose(hits.mean(1)*100,q[:,0])
    rec=dict(**tags,axis=k,before=tag(bef),after=tag(aft),better=int((hits>0).sum()),worse=int((hits<0).sum()),seeds_ahead=int((q[:,0]>0).sum()))
    if axis==0:assert (b==0).all()
    for j,v in enumerate(['acc','f1','ce']):put(rec,v,q[:,j])
    rec['cross_lo'],rec['cross_hi']=np.percentile(mix[CODES.index(aft)]-mix[CODES.index(bef)],[2.5,97.5])
    for j,v in enumerate(['init','up','down','ack','total']):rec[v]=b[:,j].mean()
    effects.append(rec)
  print(x,t,'2x2x2 accuracy',*[round(z[0].mean(0)[0],4) for z in by_cell.values()])
 if args.scan:return
 for stem,rows,n in [('seeds',sources,288),('effects',effects,72),('scores',scores,48),('curves',curves,3168)]:
  assert len(rows)==n
  emit(out/('factorial_'+stem+'.csv'),rows)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('root',type=Path)
 p.add_argument('--scripts',type=Path,required=True)
 p.add_argument('--output',type=Path,required=True)
 p.add_argument('--scan',action='store_true')
 assert __debug__
 collect(p.parse_args())
