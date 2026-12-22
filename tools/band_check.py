"""Check realized fixed-target paths, band counts and seed contrasts under all deadlines.
Raw events and hardware-balanced averages answer different questions.
One unweighted event is a (seed, receiver, packet panel, post-switch release).
"""
from verify import *
names=['baseline','fedtwincast','local_projection','mixed','active_bands','band_copy','band_joint']
parser=argparse.ArgumentParser()
parser.add_argument('conv',type=Path)
parser.add_argument('--output',type=Path)
parser.add_argument('--scripts',type=Path)
parser.add_argument('--scan',action='store_true')
parser.add_argument('--probe',action='store_true')
parser.add_argument('--tasks',nargs='+',choices=TASKS,default=TASKS)
parser.add_argument('--models',nargs='+',choices=MODELS,default=MODELS)
args=parser.parse_args()
raw=args.conv
root=raw/'analysis'
scripts=args.scripts or raw/'scripts'
checks={f:digest(scripts/f) for f in ['endpoint.py','train.py','bands.py','detail.py','iv.py','protocol.json','endpoint.json']}
assert __debug__
def audit(x,t,sd):
 k,n,valid,count=SPEC[t]
 p=root/('bands_probe' if args.probe else 'bands')/x/t/f'{sd}.npz'
 if (args.probe or args.scan) and not p.with_suffix('.json').exists():return []
 a=root/'endpoint'/x/t/p.name
 r=js(a.with_suffix('.json'))
 j=js(p.with_suffix('.json'))
 assert j['reference']==digest(a)==r['sha'] and j['source']==r['source'] and j['sha']==digest(p)
 assert j['seed']==sd and j['size']==x and j['task']==t and j['scripts']==checks and j['probe']==args.probe
 assert r['code']==checks['endpoint.py'] and r['policy']==checks['endpoint.json']
 assert r['model']==x and r['task']==t and r['seed']==sd and r['source_stage']=='confirm' and r['rounds']==360
 assert r['lock']==digest(raw/'locks'/(x+'_'+t+'.json'))
 ref=raw/'runs'/x/t/'confirm'/f"right_{sd}_{r['idx']}.npz"
 assert digest(ref)==r['source']==js(ref.with_suffix('.json'))['sha']
 z=readz(p);old=readz(a)
 ctrl=readz(ref,['server','tpred','ticks'])
 assert list(z['methods'])==names
 assert len(z['ty'])==count and np.array_equal(old['y'],z['ty'])
 tr=np.arange(1,25)*15
 assert np.array_equal(z['ticks'],tr) and np.array_equal(z['target_sha'],ctrl['server'][tr-1])
 assert np.array_equal(ctrl['tpred'][np.flatnonzero(ctrl['ticks']==360)[0]],z['oracle'][-1])
 for field in ['ticks','oracle','target_sha']:assert np.array_equal(old[field],z[field])
 ids=np.array([0,15] if args.probe else list(range(33)))
 assert z['loss'].shape==(len(ids),24,7,24)
 assert z['pred'].shape==(len(ids),7,count)
 assert z['counts'].shape==(len(ids),24,3,9)
 assert z['wire'].shape==(len(ids),24,7) and np.min(np.char.str_len(z['wire']))==64
 assert np.array_equal(z['wire'][:,:,:2],old['wire'][ids][:,:,[0,4]])
 assert np.array_equal(z['wire'][:,:,5],z['wire'][:,:,6])
 assert (z['per_packet'].sum(-1)==8432).all() and np.array_equal(z['per_packet'].shape,(len(ids),24,10))
 assert np.all(z['per_packet']>0) and z['per_packet'].max()<=1400
 assert np.all(z['counts'].sum(-1)==41) and (z['counts'][:,:,:,[3,5,6,7]]==0).all()
 assert (z['counts'][:,:13,:,1]==41).all() and (z['counts'][:,:,0,2:]==0).all()
 y=z['loss'];assert np.isfinite(y).all() and np.min(y)>=0 and (y<=y[:,:,0:1]).all()
 assert np.array_equal(y[:,:,:3],old['loss'][ids][:,:,[0,4,5]])
 assert np.array_equal(z['pred'][:,:3],old['pred'][ids][:,[0,4,5]])
 assert np.all(y[:,:13,2:]==y[:,:13,2:3])
 assert np.all(y[:,:,6]<=y[:,:,1]) and np.all(y[:,:,3]<=y[:,:,1])
 if args.probe:
  print(x,t,sd,'paired mean',y[:,13:].mean((0,1,3)).round(6))
  return [True]
 groups=readz(root/'masks360.npz',['assign','hardware'])
 assert np.array_equal(old['hardware'],groups['assign'])
 hw=groups['hardware']
 assert all(k.rsplit('_g',1)[0]==d for k,d in zip(old['hardware'],hw,strict=True))
 w=np.array([.25/np.sum(hw==v)for v in hw]);assert abs(w.sum()-1)<1.e-12 and len(set(hw))==4
 cohorts={'gnb':(np.arange(15),w)}
 for ms in (25,30,40):
  ix=np.where(old['deadline']==ms)[0]+15
  assert len(ix)==6
  cohorts['cell'+str(ms)]=(ix,np.ones(6)/6.)
 y=y[:,13:];data=[]
 tags=z['counts'][:,13:]@np.arange(9)
 assert np.all(tags<=41*8)
 accuracy,f1=scores(z['ty'],z['pred'],k)
 goal,_=scores(z['ty'],z['oracle'][-1:],k)
 for label,(f,u) in cohorts.items():
  rows=y[f]
  err=u@rows.mean((1,3))
  ac=(u@accuracy[f])*100
  fm=(u@f1[f])*100
  assert err[0]>0
  for i,name in enumerate(names):
   gid=[-1,-1,-1,0,1,2,2][i]
   scalars=0. if i<2 else (41. if i==2 else float(u@tags[f,:,gid].mean(1)))
   q=rows[:,:,i]-rows[:,:,0]
   n=0 if i in [0,2] else 1
   resp=0. if not n else float(u@old['ack'][f].sum(1)/24)
   info=dict(model=x,task=t,seed=sd,method=name,link=label,units=q.size,improved=int((q<0).sum()),ties=int((q==0).sum()),harmed=int((q>0).sum()),
     above_local=int((rows[:,:,i]>rows[:,:,2]).sum()),below_local=int((rows[:,:,i]<rows[:,:,2]).sum()),
     scalars=scalars,ack=resp,downlink=8432,err=err[i],ac=ac[i],f1=fm[i],gap=100*goal.item()-ac[i],saving=100*(1.-err[i]/err[0]))
   for refid in [1,2,3,4,5]:
    info['error_vs_'+names[refid]]=err[i]-err[refid]
    info['acc_vs_'+names[refid]]=ac[i]-ac[refid]
    info['macro_vs_'+names[refid]]=fm[i]-fm[refid]
   data.append(info)
 return data
def main():
 rows=[];table=[]
 for x,t in itertools.product(args.models,args.tasks):
  count=0
  for sd in SEEDS:
   data=audit(x,t,sd)
   if data:count+=1;rows+=data
  print(x,t,'verified',count)
 if args.scan or args.probe:return
 for x,t,link,arm in itertools.product(args.models,args.tasks,['gnb','cell25','cell30','cell40'],names):
  rr=[v for v in rows if (x,t,link,arm)==(v['model'],v['task'],v['link'],v['method'])]
  assert [v['seed'] for v in rr]==SEEDS
  out={key:rr[0][key] for key in ['model','task','method','link','downlink']}
  for k in ['units','improved','ties','harmed','above_local','below_local']:out[k]=sum(v[k]for v in rr)
  assert out['harmed']==0 and out['improved']+out['ties']==out['units']
  for key in rr[0]:
   if key not in out and key!='seed':put(out,key,[v[key] for v in rr])
  table.append(out)
 for name in names:
  sub=[v for v in table if v['method']==name]
  print(name,'improved',sum(v['improved'] for v in sub),'harmed',sum(v['harmed'] for v in sub),
   'lower mean error vs LP',sum(v['error_vs_local_projection']<0 for v in sub),len(sub))
 emit(args.output/'bands_seeds.csv',rows)
 emit(args.output/'bands_summary.csv',table)
if __name__=='__main__':main()
