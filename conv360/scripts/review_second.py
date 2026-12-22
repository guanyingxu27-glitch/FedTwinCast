"""Run the locked independent cohort using a clean seven-step validation lock."""
import argparse,sys,json,math
from pathlib import Path
import numpy as np
import review_sweep as sweep
import review_repeat as cohort
w=cohort.w
def freeze():
 root=sweep.lockfile(7)
 record=json.loads(root.read_text())
 assert record['k']==7 and record['source']==sweep.fingerprints
 assert record['size']==w.SZ and record['task']==w.TASK and record['seed']==w.SEEDS
 assert len(record['files'])==840
 # A clean user-owned lock has a distinct digest even when the choices match.
 for head in w.study['heads']:
  for name in w.orders:
   r=record['locks'][head]['methods'][name]
   assert np.argmax(r['hits'])==r['choice'] and len(r['hits'])==7
   assert r['lr']==sweep.rate(name,r['choice'])
  assert record['locks'][head]['peer']==max(w.orders[:6],key=lambda n:max(record['locks'][head]['methods'][n]['hits']))
 root2=root.with_name('repeat_input.json')
 sweep.immutable(root2,dict(choices=w.sha(root),primary=w.sha(w.sealed()),source=w.sha(cohort.P)))
 cohort.f.expath=root2
 def rates():
  assert w.sha(root)==json.loads(root2.read_text())['choices']
  return root,{t:r['methods']for t,r in record['locks'].items()}
 cohort.rates=rates
 return record
def report(record):
 csv=[]
 for n in cohort.seeds:
  cohort.verified(n)
  for head in w.study['heads']:
   for m in w.orders:
    best=record['locks'][head]
    step=best['methods'][m]['lr']
    path=w.addr(cohort.mode,n,head,m,step)
    assert w.ready(path)
    meta=json.loads(path.with_suffix('.json').read_text())
    assert meta['permit']==w.sha(sweep.lockfile(7))
    with np.load(path,allow_pickle=False)as a:
     assert int(a['ticks'][-1])==360 and float(a['lr0'])==step
     acc,f1,ce=a['test'][-1]
     assert abs(acc-np.mean(a['tpred'][-1]==a['ty']))<1e-12
     csv.append(dict(size=w.SZ,task=w.TASK,method=m,readout=head,seed=n,peer=best['peer'],accuracy=100*acc,macro_f1=100*f1,
      ce=float(ce),total=int(a['cost'][-1,8]),step=step,sha256=meta['sha']))
 assert len(csv)==120
 out=sweep.lockfile(7).with_name('repeat_scores.json')
 sweep.immutable(out,csv)
 print('REPEATED',w.SZ,w.TASK,out,w.sha(out))
def main():
 p=argparse.ArgumentParser()
 p.add_argument('phase',choices=['init','run','report','effects'])
 p.add_argument('--seeds',type=int,nargs='+',choices=cohort.seeds,default=cohort.seeds)
 p.add_argument('--heads',nargs='+',choices=w.study['heads'],default=w.study['heads'])
 p.add_argument('--methods',nargs='+',choices=w.orders,default=w.orders)
 a=p.parse_args()
 if a.phase=='effects':
  by_seed=[]
  root=w.DIR/'clean_choices'
  for n in cohort.seeds:
   contributions=[]
   for q in cohort.design['models']:
    for t in cohort.design['tasks']:
     data=json.loads((root/q/t/'repeat_scores.json').read_text())
     z=[]
     for head in ('single','multi'):
      panel={d['method']:d for d in data if d['seed']==n and d['readout']==head}
      assert set(panel)==set(w.orders)
      z.append(panel['shaped']['accuracy']-panel[panel['shaped']['peer']]['accuracy'])
     contributions.append(z[1]-z[0])
   assert len(contributions)==6
   by_seed.append(np.mean(contributions))
  up=sum(v>0 for v in by_seed);dn=sum(v<0 for v in by_seed)
  pval=min(1,2*sum(math.comb(up+dn,j)for j in range(min(up,dn)+1))/2**(up+dn))
  print('CONTRAST (pp)',list(map(float,by_seed)),float(np.mean(by_seed)),'sign-test p',float(pval))
  return
 manifest=freeze()
 if a.phase=='init':
  for sd in a.seeds:cohort.setup(sd)
 if a.phase=='run':
  cohort.repeat(a.seeds,a.heads,a.methods)
 if a.phase=='report':report(manifest)
if __name__=='__main__':main()
