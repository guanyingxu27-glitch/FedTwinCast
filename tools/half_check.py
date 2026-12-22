"""Independent end-to-end audit of the half-precision Fed-SB control."""
from verify import *
from paired_accuracy import mixed
def check(root,out,phase,models=MODELS,tasks=TASKS):
 seedscores=[];points=[];means=[];sig={}
 rates=[.008,.004,.016,.002,.032,.001,.064]
 for x,t in itertools.product(models,tasks):
  loc=root/'half_sb'/x/t;labels=SPEC[t][0]
  mat=np.zeros((7,6,2));trial={};cache={};rateref={}
  for j,sd in enumerate(SEEDS):
   ref=root/'paired'/x/t/'val'/f'fedsb_{sd}_0.npz'
   if phase=='scan' and not ref.with_suffix('.json').exists():continue
   assert js(ref.with_suffix('.json'))['sha']==digest(ref)
   ref=readz(ref)
   probe=root/'paired'/x/t/'val'/f'fedtwincast_{sd}_0.npz'
   assert js(probe.with_suffix('.json'))['sha']==digest(probe)
   setup=readz(probe,['cost'])['cost'][0,4]
   ceiling=setup+360*(8*padded(2560)+8432)+12*1031+348*1054
   setup_sb=ref['cost'][0,4]
   n=int((ceiling-setup_sb)//(9*padded(2048)))
   assert n>360 and setup_sb+(n+1)*19440>ceiling
   for k,lr in enumerate(rates):
    p=loc/'val'/f'{sd}_{k}.npz'
    if phase=='scan' and not p.with_suffix('.json').exists():continue
    meta=js(p.with_suffix('.json'))
    assert meta['sha']==digest(p) and (meta['phase'],meta['seed'],meta['k'])==('val',sd,k)
    for u,v in meta['sources'].items():assert sig.setdefault(u,v)==v
    z=readz(p);trial[p.name]=meta['sha']
    assert all(z[key]==y for key,y in {'task':t,'size':x,'seed':sd,'k':k,'rate':lr,'cap':ceiling}.items())
    assert not {'test','tpred','ty','tce'}.intersection(z)
    assert z['basis']==ref['basis_sha'] and z['roster']==ref['roster'] and z['readout']==ref['readout']
    assert np.array_equal(z['vy'],ref['vy'])
    assert rateref.setdefault(sd,str(z['extended']))==str(z['extended'])
    assert np.array_equal(z['ticks'],[h-offset for h in (360,n) for offset in (24,18,12,6,0)])
    scorecheck(z['vy'],z['vpred'],z['valid'],labels)
    assert z['wire'].shape==(n,2) and z['server'].shape==(n,)
    assert np.all(np.char.str_len(z['wire'])==64) and np.all(np.char.str_len(z['server'])==64)
    assert np.allclose(z['rates'][:360],ref['rates']*(lr/rates[0]),rtol=2e-14,atol=1.e-14)
    assert np.array_equal(z['rates'][360:],np.full(n-360,.02*lr))
    cc=z['cost'];a=np.arange(1,n+1)
    assert cc.shape==(n,9) and np.all(cc[:,4]==setup_sb) and np.all(cc[:,7]==0)
    for idx,amt in [(1,8*2048),(2,2048),(5,8*2160),(6,2160)]:
     assert np.array_equal(cc[:,idx],a*amt)
    assert np.array_equal(cc[:,8],a*19440+setup_sb) and cc[-1,8]<=ceiling
    mat[k,j]=z['valid'][:,0].reshape(2,5).mean(1)
    points.append(dict(model=x,task=t,seed=sd,idx=k,rate=lr,round=n,cap=int(ceiling),
       early=mat[k,j,0]*100,late=mat[k,j,1]*100,sha=meta['sha']))
    cache[sd,k]=z
  print(x,t,'FP16 validation',len(trial),'/42')
  if phase=='scan':continue
  winner=mat.mean(1).argmax(0)
  assert len(trial)==42
  if phase=='grid':continue
  a0=loc/'selection.json';choice=js(a0)
  assert choice['files']==trial and choice['model']==sig and choice['horizon']==n and choice['cap']==ceiling
  assert np.array_equal(winner,choice['choices']) and np.allclose(mat.mean(1),choice['scores'],rtol=1e-13,atol=1e-14)
  for j,(k,at) in enumerate(zip(winner,[360,n])):
   keys=dict(model=x,task=t,protocol=['shared','cap'][j],rate=rates[k],round=at,cap=int(ceiling))
   acc=[];hits=[];pair=[]
   for sd in SEEDS:
    p=loc/'held'/f'{sd}_{k}.npz'
    m=js(p.with_suffix('.json'));assert m['sha']==digest(p) and m['phase']=='held' and m['sources']==sig
    q=readz(p)
    assert q['lock']==digest(a0)
    assert all(np.array_equal(q[a],v) for a,v in cache[sd,k].items())
    assert list(q['test_ticks'])==[h for i,h in zip(winner,[360,n]) if i==k]
    pos=list(q['test_ticks']).index(at)
    scorecheck(q['ty'],q['tpred'],q['test'],labels,q['tce'])
    x0=root/'lowlift'/x/t/'held'/f'{sd}.npz'
    assert digest(x0)==js(x0.with_suffix('.json'))['sha']
    z=readz(x0)
    assert all(np.array_equal(q[a],z[a]) for a in ['readout','roster','ty'])
    assert z['cost'][-1,8]==ceiling
    a,b,c=q['test'][pos]*[100,100,1]
    gap=z['test'][-1]*[100,100,1]-[a,b,c]
    hits.append(np.array([z['tpred'][-1],q['tpred'][pos]])==z['ty'])
    r=dict(**keys,seed=sd,accuracy=a,f1=b,ce=c,init=int(setup_sb),upload=at*17280,down=at*2160,
       feedback=0,total=int(q['cost'][at-1,8]),acc_gap=gap[0],f1_gap=gap[1],ce_gap=gap[2],sha=m['sha'])
    seedscores.append(r);pair.append(r)
   res=dict(**keys,init=pair[0]['init'],upload=pair[0]['upload'],down=pair[0]['down'],total=pair[0]['total'])
   for nm in ['accuracy','f1','ce','acc_gap','f1_gap','ce_gap']:put(res,nm,[r[nm] for r in pair])
   dif=mixed(np.stack(hits,1))
   res['cross_lo'],res['cross_hi']=np.percentile(dif[0]-dif[1],[2.5,97.5])
   means.append(res)
   print('comparison',at,rates[k],*(round(res[nm],4) for nm in ['accuracy','acc_gap','cross_lo','cross_hi']))
 if phase!='scan':emit(out/'half_scan.csv',points)
 if phase=='held':emit(out/'half_seeds.csv',seedscores);emit(out/'half_scores.csv',means)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('phase',choices=['scan','grid','held']);p.add_argument('root',type=Path);p.add_argument('out',type=Path)
 p.add_argument('--models',nargs='+',choices=MODELS,default=MODELS)
 a=p.parse_args()
 check(a.root,a.out,a.phase,a.models)