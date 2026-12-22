"""Verify the post-grid sensitivity. Preserve primary tables and rate locks."""
from verify import *
from paired_accuracy import mixed,NAMED
class Extension(Trial):
 def setup(self):
  self.extra=self.a/'shared_range'/self.x/self.t
  self.p=self.extra/'selection.json'
 def readout(self,sd,held):
  # The fixed features are still those prepared after the original first lock.
  primary=Trial(self.a,self.s,self.x,self.t)
  return primary.readout(sd,held)
 def getfile(self,kind,seed,m,k):
  return self.extra/kind/f'{m}_{seed}_{k}.npz' if k>6 else super().getfile(kind,seed,m,k)
def check(root,out,phase,models=MODELS,tasks=TASKS,scripts=None):
 if scripts is None:scripts=root.resolve().parent/'scripts'
 grid=[];evidence=[];table=[];panel=[];paired=[]
 for x,t in itertools.product(models,tasks):
  prim=Trial(root,scripts,x,t)
  ext=Extension(root,scripts,x,t);ext.setup()
  pre=js(prim.p);prim.selection=pre['choice']
  if phase=='held':
   sel=js(ext.p);ext.selection=sel['choice']
   assert sel['primary']==digest(prim.p) and sel['scope']=='held'
   assert sel['size']==x and sel['task']==t and sel['codes']['extend_lr.py']==digest(scripts/'extend_lr.py')
  prefix=dict(model=x,task=t)
  lines=[];count=0;recount=0;truth=None;rosters={};allh={};vals={}
  for m in METHODS:
   ss=pre['choice'][m];rates=ext.plan['rates'][m];base=rates[ss]
   assert len(rates)==len(set(rates))==7 and base>0.
   if base==max(rates):rates.extend([base*a for a in (2,4,8)])
   elif base==min(rates):rates.extend([base/a for a in (2,4,8)])
   zz=[]
   for k,rate in enumerate(rates):
    g=[];obj=ext if k>=7 else prim
    if k>=7:count+=6
    for sd in SEEDS:
     f=obj.getfile('val',sd,m,k)
     if k>=7 and phase=='scan' and not f.with_suffix('.json').is_file():continue
     if k>=7:recount+=1
     z,j=obj.file('val',sd,m,k)
     if k<7:assert j['sha']==pre['files'][f.name]
     else:assert j['codes']['extend_lr.py']==digest(scripts/'extend_lr.py')
     assert rosters.setdefault(sd,str(z['roster']))==str(z['roster'])
     allh[f.name]=j['sha']
     q=z['valid'].mean(0)
     g.append(q)
     evidence.append(dict(**prefix,method=m,seed=sd,k=k,lr=rate,acc=100*q[0],f1=100*q[1],ce=q[2],sha=j['sha']))
    if len(g)==6:zz.append(np.mean(g,axis=0))
   assert np.array_equal(zz[:7],pre['scores'][m])
   assert int(np.argmax(np.asarray(zz)[:7,0]))==ss
   if phase=='scan':continue
   assert len(zz)==len(rates)
   best=int(np.argmax(np.asarray(zz)[:,0]))
   assert best==ss or best>=7
   for k,(lr,rec) in enumerate(zip(rates,zz)):
    grid.append(dict(**prefix,method=m,k=k,lr=lr,acc=rec[0]*100,f1=rec[1]*100,ce=rec[2],nominal=int(k==ss),extended=int(k==best)))
   if phase!='held':continue
   assert sel['choice'][m]==best and sel['rates'][m]==rates and np.array_equal(sel['scores'][m],zz)
   runner=ext if best>=7 else prim
   tab=dict(**prefix,method=m,primary=ss,selected=best,rate=rates[best],edge=int(rates[best] in [max(rates),min(rates)]),
       validation=zz[best][0]*100,improvement=(zz[best][0]-zz[ss][0])*100)
   rows=[];scores=[]
   for sd in SEEDS:
    z,j=runner.file('held',sd,m,best)
    if truth is None:truth=z['ty']
    assert np.array_equal(truth,z['ty']) and rosters[sd]==str(z['roster'])
    rows.append(z['tpred'][-1]==truth);scores.append(z['test'][-1]*[100,100,1])
    evidence1=dict(**prefix,method=m,seed=sd,k=best,rate=rates[best],accuracy=scores[-1][0],f1=scores[-1][1],ce=scores[-1][2],sha=j['sha'])
    paired.append(evidence1)
   for tag,v in zip(('test_acc','test_f1','test_ce'),zip(*scores)):put(tab,tag,list(v))
   lines.append(rows);vals[m]=np.mean(scores,0)
   table.append(tab)
  print(x,t,'outside',recount,'/',count)
  if phase!='held':continue
  assert allh==sel['files']
  ours=METHODS.index('fedtwincast');ids=[METHODS.index(m) for m in NAMED]
  boot=mixed(np.stack(lines));gap=boot[ours]-boot[ids].max(0)
  v=vals['fedtwincast'];best=max(NAMED,key=lambda k:vals[k][0])
  panel.append(dict(**prefix,ref=best,accuracy=v[0],best=vals[best][0],acc_margin=v[0]-vals[best][0],
     low=np.percentile(gap,2.5),high=np.percentile(gap,97.5),f1_margin=v[1]-max(vals[m][1]for m in NAMED),
     ce_margin=v[2]-min(vals[m][2]for m in NAMED)))
  print(best,round(v[0]-vals[best][0],4),np.percentile(gap,[2.5,97.5]))
 if phase!='scan':
  emit(out/'range_validation.csv',evidence);emit(out/'range_grid.csv',grid)
 if phase=='held':
  emit(out/'range_seeds.csv',paired);emit(out/'range_scores.csv',table);emit(out/'range_envelope.csv',panel)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('phase',choices=['scan','grid','held']);p.add_argument('root',type=Path);p.add_argument('out',type=Path)
 p.add_argument('--models',nargs='+',choices=MODELS,default=MODELS)
 p.add_argument('--scripts',type=Path)
 a=p.parse_args()
 check(a.root,a.out,a.phase,a.models,scripts=a.scripts)
