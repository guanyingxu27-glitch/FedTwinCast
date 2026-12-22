"""Common target alignment and label changes on fixed 30 ms traces, without further model access.
The complete transmitted target is a counterfactual fidelity reference, not a label oracle.
"""
from review_tails import *
from review_comm import SD,benchmeta
from review_measures import rowCI
key=['panel','model','task','seed','link','receiver','method']
def gather():
 U=[]
 for f in sorted(SD.glob('sharedtest_*_6200?.npz')):
  meta=benchmeta(f.stem)
  assert digest(f.read_bytes())==meta['sha']
  with np.load(f,allow_pickle=False)as z:
   y=z['label'];who=z['original'];skew=z['skew'];pred=z['pred'];names=z['methods'].tolist();profiles=z['profile']
  assert names[0]=='baseline' and names[-1]=='complete'
  assert len(y)==pred.shape[-1] and (pred[:,-1]==pred[0,-1,0]).all()
  B=pred[:,0:1];T=pred[:,-1:];P=pred
  old=B!=T;cur=P!=T;diff=P!=B;fix=(P==y)&(B!=y);broken=(P!=y)&(B==y)
  target_right=T==y
  sets=dict(previous=old,unmatched=cur,changed=diff,moved_to=old&~cur,moved_from=cur&~old,elsewhere=diff&cur&old,
     fix=fix,broken=broken,correct_to_target=fix&~cur,wrong_to_target=broken&~cur,
     correct_off_target=fix&~old,wrong_off_target=broken&~old,fix_else=fix&cur&old,broken_else=broken&cur&old)
  for panel,assignment in [('balanced',who),('common',None),('skew',skew)]:
   shape=pred.shape[:3]
   arrays={}
   for name,x in sets.items():
    if assignment is not None:
     x=x&(assignment==np.arange(24)[:,None])
    arrays[name]=np.broadcast_to(x.sum(axis=-1),shape).ravel()
   it=pd.MultiIndex.from_product([profiles,names,range(24)],names=['link','method','receiver'])
   U.append(pd.DataFrame(arrays,index=it).reset_index().assign(panel=panel,model=meta['model'],task=meta['task'],seed=meta['seed']))
 d=pd.concat(U,ignore_index=True)
 assert len(d)==155520 and not d.duplicated(key).any()
 verify=read('shared_devices')[key+['size','original','correct','worse_param','rel_reduction','acc','fix','broken']]
 d=d.merge(verify,on=key+['fix','broken'],validate='one_to_one')
 assert len(d)==155520
 assert d.eval('fix==correct_to_target+correct_off_target+fix_else').all()
 assert d.eval('broken==wrong_to_target+wrong_off_target+broken_else').all()
 assert d.eval('changed==moved_to+moved_from+elsewhere').all()
 assert d.eval('unmatched-previous==moved_from-moved_to').all()
 d['better']=d.unmatched<d.previous;d['worse']=d.unmatched>d.previous;d['improved_wrong']=(d.fix<d.broken)&d.better
 d['retained_argmax']=d.changed==0
 d['improved_correct']=(d.fix>d.broken)&d.better
 d['target_diff']=100*(d.previous-d.unmatched)/d['size'];d['real_diff']=100*(d.fix-d.broken)/d['size']
 return d
def summarize(d):
 x=['size','previous','unmatched','changed','moved_to','moved_from','elsewhere','fix','broken','correct_to_target','wrong_to_target','correct_off_target','wrong_off_target','fix_else','broken_else','better','worse','improved_wrong','improved_correct','retained_argmax']
 rows=[];checks=[]
 for k,r in d.groupby(['panel','model','method']):
  a=dict(zip(['panel','model','method'],k))
  g=r.groupby('seed')[['target_diff','real_diff']].mean()
  rows.append(dict(**a,**r[x].sum().to_dict(),clients=len(r),**rowCI(g.target_diff.to_numpy(),'alignment'),**rowCI(g.real_diff.to_numpy(),'accuracy')))
  for (task,seed),z in r.groupby(['task','seed']):
   checks.append(dict(**a,task=task,seed=seed,**z[x].sum().to_dict(),clients=len(z),alignment=z.target_diff.mean(),accuracy=z.real_diff.mean()))
 out=pd.DataFrame(rows)
 assert np.array_equal(out.improved_correct+out.improved_wrong<=out.better,np.ones(len(out),bool))
 save(pd.DataFrame(checks),'fidelity_task_seeds');save(out,'fidelity')
 print(out.query("panel=='balanced' and method in ['local_projection','fedtwincast','complete','singleton']")[['model','method','previous','unmatched','moved_to','moved_from','elsewhere','fix','broken','correct_to_target','wrong_to_target','better','worse','improved_wrong','alignment','alignment_lo','alignment_hi']].round(4).to_string(index=False))
if __name__=='__main__':summarize(gather())
