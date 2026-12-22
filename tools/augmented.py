"""Paired precision audit after locking. Never used to choose a protocol.
Include the symmetric half-precision control as a seventh transmission option.
The second interval resamples a seed and test-example axis, keeping each draw
common across methods. This quantifies sensitivity to the finite test cohort,
not the effect of an independent new site, language, backbone or data source.
"""
from verify import *
NAMED=['ffa','flex','rot','fedex','fedotab','fedsb','sb16']
OUR='fedtwincast'
def mixed(correct,rounds=5000):
 # Inputs indexed by [method, seed, example]. Draw a Cartesian replicate.
 _,n,count=correct.shape
 assert n==6
 rng=np.random.default_rng(783916)
 hits=np.empty((len(correct),rounds))
 seedcounts=np.eye(n,dtype=float)[seeds].sum(1)
 assert seedcounts.shape==(rounds,n)
 samples=correct.reshape(-1,count).astype(np.float64)
 rows=np.arange(count)
 for i in range(0,rounds,200):
  h=min(200,rounds-i)
  ids=rng.integers(count,size=(h,count))
  w=np.bincount((ids+count*np.arange(h)[:,None]).ravel(),minlength=h*count).reshape(h,count)
  assert np.all(w.sum(1)==len(rows))
  v=(samples@w.T.astype('f8')).reshape(len(correct),n,h)
  hits[:,i:i+h]=np.einsum('msh,hs->mh',v,seedcounts[i:i+h],optimize=True)
 return hits*100./(n*count)
def cell(base,x,t,protocol,withlow=True):
 q=base/'analysis'
 methods=METHODS+(['low'] if protocol!='original' and withlow else [])
 assert protocol=='cap' and withlow
 methods+=['sb16']
 T=SPEC[t][-1]
 y=None
 same={}
 points=[];hits=[];costs=[]
 for method in methods:
  pts=[];ok=[];fee=[]
  for seed in SEEDS:
   ref=q/'triallock'/x/(t+'.json')
   m=method
   if m=='sb16':
    sb=q/'half_sb'/x/t
    idx=js(sb/'selection.json')['choices'][1]
    f=sb/'held'/f'{seed}_{idx}.npz'
    assert readz(f,['lock'])['lock']==digest(sb/'selection.json')
    assert int(readz(f,['test_ticks'])['test_ticks'][-1])==js(sb/'selection.json')['horizon']
   elif m=='low':
    f=q/'lowlift'/x/t/'held'/f'{seed}.npz'
    assert js(f.with_suffix('.json'))['rate_lock']==digest(ref)
   elif protocol=='shared':
    idx=js(ref)['choice'][m]
    f=q/'paired'/x/t/'held'/f'{m}_{seed}_{idx}.npz'
    assert js(f.with_suffix('.json'))['confirm']==digest(ref)
   elif protocol=='cap':
    folder=q/'totalcap'/x/t;ck=folder/'choice'/(m+'.json')
    idx=js(ck)['choice']
    f=folder/'held'/f'{m}_{seed}_{idx}.npz'
    assert js(ck)['full']==digest(ref) and str(readz(f,['lock'])['lock'])==digest(ck)
   else:
    assert protocol=='original'
    f,=list((base/'runs'/x/t/'confirm').glob(f'{m}_{seed}_*.npz'))
    assert js(f.with_suffix('.json'))['rounds']==360
   assert digest(f)==js(f.with_suffix('.json'))['sha']
   d=readz(f,['tpred','test','tce','ty','roster','cost'])
   assert str(d['roster'])==same.setdefault(seed,str(d['roster']))
   if y is None:y=d['ty']
   assert np.array_equal(y,d['ty']) and len(y)==T
   pi=d['tpred'].reshape(-1,T)[-1]
   score=d['test'].reshape(-1,3)[-1]
   scorecheck(y,pi[None,:],score[None,:],SPEC[t][0],d['tce'].reshape(-1,T)[-1:])
   pts.append(score*[100.,100.,1.])
   fee.append(d['cost'].reshape(-1,9)[-1,4:])
   ok.append(pi==y)
  points.append(pts);costs.append(fee);hits.append(ok)
 values=np.array(points)
 costs=np.asarray(costs)
 cap=costs[methods.index('low'),0,4]
 assert np.max(costs[:,:,4])==cap and np.min(costs[methods.index('low'),:,4])==cap
 for sd in SEEDS:
  half=js(q/'half_sb'/x/t/'selection.json')
  assert cap==half['cap'] and np.min(costs[methods.index('sb16'),:,4])+19440>cap
 hits=np.array(hits,dtype='i1')
 assert np.all(costs[:,:,:4].sum(-1)==costs[:,:,4])
 assert np.allclose(hits.mean(-1)*100.,values[:,:,0],rtol=0,atol=1.e-12)
 boot=mixed(hits)
 keep=[];summary=[];table=[]
 for focal in ([OUR] if protocol=='original' or not withlow else (['low'] if protocol=='cap' else [OUR,'low'])):
  i=methods.index(focal)
  rivals=METHODS+['sb16']
  prefix=dict(protocol=protocol,model=x,task=t,variant=focal)
  for m in rivals:
   j=methods.index(m)
   row=dict(**prefix,method=m,named=int(m in NAMED),items=T,replicates=len(SEEDS))
   delta=hits[i]-hits[j]
   row['gain']=int((delta>0).sum());row['lost']=int((delta<0).sum())
   for k,name in enumerate(('acc','macro_f1','ce')):
    z=values[i,:,k]-values[j,:,k]
    put(row,name,z)
    row[name+'_pos']=int((z>0).sum());row[name+'_neg']=int((z<0).sum())
   assert abs(row['acc']-100*delta.mean())<1.e-10
   row['crossed_lo'],row['crossed_hi']=np.percentile(boot[i]-boot[j],[2.5,97.5])
   for k,key in enumerate(('init','upload','down','ack','total')):
    row[key+'_ours']=costs[i,:,k].mean()
    row[key+'_ref']=costs[j,:,k].mean()
   keep.append(row)
  for group,scope in [('named',NAMED),('with_controls',rivals)]:
   ids=[methods.index(m)for m in scope]
   f=dict(**prefix,scope=group)
   for k,name in enumerate(('acc','macro_f1','ce')):
    v=values[:,:,k].mean(1)
    j=ids[np.argmin(v[ids]) if k==2 else np.argmax(v[ids])]
    f[name+'_ref']=methods[j];f[name]=v[i];f[name+'_best']=v[j];f[name+'_margin']=v[i]-v[j]
   v=costs[:,:,4].mean(1);j=ids[np.argmin(v[ids])]
   f['cheapest']=methods[j];f['total_bytes']=v[i];f['min_bytes']=v[j]
   gaps=boot[i]-boot[ids].max(0)
   f['maxgap_lo'],f['maxgap_hi']=np.percentile(gaps,[2.5,97.5])
   f['simul_lo'],f['simul_hi']=np.percentile(gaps,[2.5/6,100.-2.5/6])
   f['win_boot_fraction']=np.mean(gaps>0.)
   summary.append(f)
 for i,m in enumerate(methods):
  f=dict(protocol=protocol,model=x,task=t,method=m)
  for k,name in enumerate(('acc','macro_f1','ce')):put(f,name,values[i,:,k])
  f['crossed_lo'],f['crossed_hi']=np.percentile(boot[i],[2.5,97.5])
  for k,key in enumerate(('init','upload','down','ack','total')):f[key]=costs[i,:,k].mean()
  table.append(f)
 return keep,summary,table
def main():
 p=argparse.ArgumentParser()
 p.add_argument('root',type=Path,help="Staged conv360 directory with runs/ and analysis/")
 p.add_argument('--protocol',choices=['cap'],required=True)
 p.add_argument('--models',nargs='+',default=MODELS,choices=MODELS)
 p.add_argument('--tasks',nargs='+',default=TASKS,choices=TASKS)
 p.add_argument('--omit-low',action='store_true')
 p.add_argument('--output',type=Path)
 args=p.parse_args()
 assert __debug__ and (not args.omit_low or args.protocol=='shared')
 panels=[[],[],[]]
 for x,t in itertools.product(args.models,args.tasks):
  records=cell(args.root,x,t,args.protocol,not args.omit_low)
  for r in records[1]:
   if r['scope']=='named':
    print(x,t,r['variant'],r['acc_ref'],*(round(r[k],4)for k in ['acc','acc_best','acc_margin','maxgap_lo','maxgap_hi','macro_f1_margin','ce_margin']),flush=True)
  for col,rows in zip(panels,records):col.extend(rows)
 if args.output:
  for col,key in zip(panels,['contrasts','envelope','methods']):
   emit(args.output/('augmented_'+args.protocol+'_'+key+'.csv'),col)
if __name__=='__main__':main()
