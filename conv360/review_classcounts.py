"""Recount classes from archived forward passes; no model execution, fitting or selection.
Exports sufficient class totals without text, features, individual test labels or predictions.
"""
from review_inventory import *
import argparse
K={'massive':60,'clinc':150,'banking':77}
def read(name):return pd.read_csv(RT/(name+'.csv'))
def publish(name,**kw):
 p=RT/(name+'.npz')
 assert p.resolve()==p and p.is_relative_to(RT)
 tmp=p.with_suffix('.building')
 for a in kw.values():assert a.dtype.kind in 'ui'
 with tmp.open('xb')as w:np.savez_compressed(w,**kw)
 with np.load(tmp,allow_pickle=False)as a:
  assert set(a.files)==set(kw)
  for k,b in kw.items():np.testing.assert_array_equal(a[k],b)
 tmp.replace(p)
 print(p.name,p.stat().st_size,fingerprint(p),flush=True)
def cellular():
 d=read('shared_devices')
 keys=['model','task','seed','link','panel','receiver','method']
 index=pd.MultiIndex.from_frame(d[keys]);assert index.is_unique and len(index)==155520
 out=np.zeros((len(index),3,150),np.uint16)
 # Use a row loop over receivers, not the flattened offsets of client_eval.
 for r in read('shared_sources').itertuples():
  p=B/'bench'/r.shared_file
  assert p.parent==B/'bench' and fingerprint(p)==r.result_sha
  with np.load(p,allow_pickle=False)as a:
   y=a['label'].astype(int);pred=a['pred'].astype(int)
   ms=a['methods'].tolist();profiles=a['profile'].tolist()
   assert len(y)==r.n and pred.shape==(6,10,24,r.n)
   n=K[r.task];assert y.min()>=0 and pred.min()>=0 and max(y.max(),pred.max())<n
   for part,f in [('balanced','original'),('common',None),('skew','skew')]:
    assignment=None if f is None else a[f]
    ix=pd.MultiIndex.from_product([[r.model],[r.task],[r.seed],profiles,[part],range(24),ms],names=keys)
    loc=index.get_indexer(ix).reshape(6,24,10);assert loc.min()>=0
    for i in range(24):
     sl=slice(None) if f is None else assignment==i
     labels=y[sl]
     true=np.bincount(labels,minlength=n)
     ids=loc[:,i].reshape(-1)
     assert 0<len(labels)<65535 and not out[ids].any()
     z=pred[:,:,i,:].reshape(60,r.n)[:,sl]
     out[ids,0,:n]=true
     out[ids,1,:n]=[np.bincount(v,minlength=n) for v in z]
     out[ids,2,:n]=[np.bincount(labels[labels==v],minlength=n)for v in z]
 assert (out[:,0].sum(1)==d['size']).all() and (out[:,2].sum(1)==d.correct).all()
 publish('client_class_counts',true=out[:,0],guessed=out[:,1],correct=out[:,2])
 f=200.*out[:,2]/np.maximum(1,out[:,0]+out[:,1])
 f1=f.sum(1)/np.count_nonzero(out[:,0],1)
 v=d[keys].copy();v['macro_f1']=f1
 orig=v[v.method=='baseline'].drop(columns=['method']).rename(columns={'macro_f1':'original_f1'})
 m=v.merge(orig,on=keys[:-1],sort=False,validate='many_to_one')
 assert v[keys].equals(m[keys])
 m['delta_pp']=m.macro_f1-m.original_f1
 assert (m.query("method=='baseline'").delta_pp.abs()<=1e-12).all()
 save(m,'client_macro_f1')
def final(early):
 records=[];numbers=[]
 def add(panel,r,p,y,z,head,acc,f1,rec):
  n=K[r.task]
  z=z.astype(int);y=y.astype(int)
  assert z.shape==y.shape and y.ndim==1 and len(y)<65535
  assert min(y.min(),z.min())>=0 and max(y.max(),z.max())<n
  raw=np.zeros((3,150),np.uint16)
  for i,x in enumerate((y,z,z[z==y])):raw[i,:n]=np.bincount(x,minlength=n)
  t,g,c=raw
  acc0=100*c.sum()/len(y)
  f10=(200.*c/np.maximum(t+g,1))[t>0].mean()
  assert abs(acc-acc0)<1e-9 and abs(f1-f10)<1e-9,(panel,p.name,acc,acc0,f1,f10)
  records.append(dict(panel=panel,model=r.model,task=r.task,head=head,method=r.method,seed=r.seed,round=rec,
   n=len(y),correct=int(c.sum()),classes=int((t>0).sum()),accuracy=acc0,macro_f1=f10,file_sha256=fingerprint(p)))
  numbers.append(raw)
 for src in ['journal','equal']+([]if early else ['wider','repeat']):
  j=src=='journal'
  g=pd.read_csv(RF/'results_journal_seeds.csv')if j else read(src+'_seeds')
  assert len(g)==(360 if j else 720)
  for r in g.itertuples():
   f=origref(r)if j else CR/r.heldout
   assert f.is_relative_to(CR) and f.resolve()==f and fingerprint(f)==r.sha
   with np.load(f,allow_pickle=False)as a:
    assert int(a['ticks'][-1])==360
    add(src,r,f,a['ty'],a['tpred'][-1],'multi'if j else r.head,r.acc,r.f1,360)
 for r in read('noack_audit').itertuples():
  p=B/'noack'/r.model/r.task/f'{r.seed}_{r.method}.npz'
  assert fingerprint(p)==r.sha
  with np.load(p,allow_pickle=False)as a:
   for panel,field,score,n in [('protected','tpred','test',360),('original','baseline','original',360),('at_cap','noack_pred','noack_final',360+r.more)]:
    y=a['ty'];z=a[field]if panel=='at_cap'else a[field][-1]
    z0=a[score]if panel=='at_cap'else a[score][-1]
    add(panel,r,p,y,z,'multi',100*z0[0],100*z0[1],n)
 f=pd.DataFrame(records)
 assert len(f)==(1404 if early else 2844)
 assert not f.duplicated(['panel','model','task','seed','head','method']).any()
 if not early:
  g=np.stack(numbers)
  save(f,'final_score_rows')
  publish('final_class_counts',true=g[:,0],guessed=g[:,1],correct=g[:,2])
 print('confirmed independent scores by protocol',f.groupby('panel').size().to_dict())
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--initial',action='store_true')
 p.add_argument('--final-only',action='store_true')
 a=p.parse_args()
 if not a.final_only:cellular()
 final(a.initial)
