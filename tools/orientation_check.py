"""Validation only. Neither cohort's held predictions are inputs."""
import numpy as np
from pathlib import Path
import hashlib,itertools,json,csv,argparse
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def js(p):return json.loads(p.read_bytes())
def table(path,rows):
 with path.open('w',encoding='utf-8-sig',newline='')as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def score(y,p):
 assert y.dtype.kind in 'ui' and p.dtype.kind in 'ui'
 K=max(1+int(y.max()),1+int(p.max()))
 z=np.bincount(y.astype('i8')*K+p,minlength=K*K).reshape(K,K)
 num=z.sum(1);active=num>0;pred=z.sum(0)
 return 100.*np.mean(y==p),100.*np.mean((2.*np.diag(z)[active])/(num+pred)[active])
def load(p):
 with np.load(p,allow_pickle=False)as f:
  assert not {'test','testpred','testlog','held','ty','true','testcost'}&set(f.files)
  return {k:f[k]for k in f.files}
KEYS=[''.join(a)for a in itertools.product('TW','01','012')]
CELLS=list(itertools.product(['q15','q30'],['massive','clinc','banking']))
def check(d,scripts,x,t,sd,key,stage,chosen):
 p=d/'orientation'/x/t/stage/str(sd)/(key+'.npz')
 j=p.with_suffix('.json')
 if not j.is_file():return
 r=js(j)
 where=stage=='paired'
 assert (r['model'],r['task'],r['seed'],r['stage'],r['spec'])==(x,t,sd,stage,key)
 assert r['sha']==sha(p) and r['payload']==2560 and r['rate']==(.004,.008,.012)[int(key[2])]
 assert all(sha(scripts/file)==v for file,v in r['codes'].items())
 assert {'ORIENT.txt','orientation.py','shapeopt.py'}<=set(r['codes'])
 a=load(p)
 assert a['ticks'].tolist()==[336,342,348,354,360]
 assert len(a['uplink'])==len(a['server'])==360 and a['valid'].shape==(5,3)
 assert np.isfinite(a['energy']).all() and np.isfinite(a['valid']).all()
 assert a['down'].tolist()==([8432]*360 if where else [])
 assert r['selection']==(sha(scripts/'pick_orientation.json')if where else '')
 if where:ref=d/'packetshape'/x/t/'shaped'/'val'/(str(sd)+'.npz')
 else:ref=d/'shapeprobe'/x/t/str(sd)/('soft0.npz' if x=='q30'and t=='banking' else 'soft1.npz')
 b=load(ref);rr=js(ref.with_suffix('.json'))
 assert rr['sha']==sha(ref)
 assert r['roster']==(str(b['roster']) if where else rr['roster'])
 assert np.array_equal(a['vy'],b['vy']) and np.array_equal(a['ticks'],b['ticks'][-5:])
 if not where and key==('T00'if x=='q30'and t=='banking'else 'T02'):
  assert np.array_equal(a['vpred'],b['vpred'][-5:]) and np.array_equal(a['valid'],b['valid'][-5:])
  for n in ('server','uplink'):assert np.array_equal(a[n],b[n]),(p,n)
 def vals(e):
  metrics=[score(e['vy'],k)for k in e['vpred'][-5:]]
  np.testing.assert_allclose(np.asarray(metrics)[:,0],100*e['valid'][-5:,0],rtol=1.e-8,atol=1.e-8)
  return np.r_[np.mean(metrics,0),e['valid'][-5:,2].mean()]
 v=vals(a);base=vals(b)
 assert abs(v[0]/100-r['acc'])<1.e-8
 return dict(model=x,task=t,seed=sd,spec=key,rate=r['rate'],acc=v[0],ref=base[0],margin=v[0]-base[0],f1=v[1],f1_gap=v[1]-base[1],
             loss=v[2],loss_gap=v[2]-base[2],samples=len(a['vy']),sha=r['sha'],control=rr['sha'],source=p.relative_to(d).as_posix())
def main():
 p=argparse.ArgumentParser()
 p.add_argument('stage',choices=['dev','paired'])
 p.add_argument('base',type=Path)
 p.add_argument('--scripts',type=Path)
 p.add_argument('--scan',action='store_true')
 p.add_argument('--output',type=Path)
 args=p.parse_args()
 assert __debug__
 s=args.scripts or args.base/'scripts';root=args.base/'analysis';choice=s/'pick_orientation.json'
 stage=args.stage;dev=stage=='dev'
 keys=KEYS if dev else [js(choice)['selected']]
 seeds=range(62001,62003) if dev else range(62003,62007)
 data=[]
 for x,t in CELLS:
  begin=len(data)
  for sd,k in itertools.product(seeds,keys):
   y=check(root,s,x,t,sd,k,stage,choice)
   if y:data.append(y)
   elif not args.scan:raise FileNotFoundError((x,t,sd,k))
  if args.scan:print(x,t,len(data)-begin,'/',len(seeds)*len(keys))
 if args.scan:return
 tab=args.output
 tab.mkdir(parents=True,exist_ok=True)
 table(tab/('orientation_'+stage+'_seeds.csv'),data)
 audit=[]
 for k in keys:
  sub=[a for a in data if a['spec']==k];ds=[];ls=[];fs=[]
  for x,t in CELLS:
   rows=[a for a in sub if (a['model'],a['task'])==(x,t)]
   def avg(n):return float(np.mean([a[n] for a in rows]))
   ds.append(avg('margin'));ls.append(avg('loss_gap'));fs.append(avg('f1_gap'))
  score0=float(np.mean(ds))+min(ds)/3
  audit.append(dict(spec=k,mean=float(np.mean(ds)),minimum=min(ds),criterion=score0,loss_gap=float(np.mean(ls)),
                    f1_gap=float(np.mean(fs)),nonnegative=sum(z>=0 for z in ds),**{x+'_'+t:y for (x,t),y in zip(CELLS,ds)}))
 audit.sort(key=lambda u:(-u['criterion'],u['loss_gap'],u['spec']))
 table(tab/('orientation_'+stage+'_grid.csv'),audit)
 win=audit[0]
 for a in audit:print(a['spec'],*(round(a[k],5)for k in ('mean','minimum','criterion','loss_gap')),a['nonnegative'])
 if dev:
  decision={'protocol':sha(s/'ORIENT.txt'),'codes':sha(s/'orientation.py'),'selected':win['spec'],'advance':win['mean']>0,
            'rows':len(data),'records':hashlib.sha256('\n'.join(k['sha']for k in data).encode()).hexdigest()}
  if not choice.exists() and decision['advance']:choice.write_bytes((json.dumps(decision,sort_keys=True)+'\n').encode())
  if choice.exists():assert js(choice)==decision
 else:
  decision=dict(selected=win['spec'],rows=len(data),advance=(win['mean']>=.05 and win['nonnegative']>=4 and win['minimum']>=-.25 and win['loss_gap']<=.005))
 print(stage,decision['selected'],decision['advance'])
if __name__=='__main__':main()
