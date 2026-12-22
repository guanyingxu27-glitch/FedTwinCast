"""Reconcile the local interval control and five gain policies on the same 5G replays.
The first 13 versions are excluded from active delivery comparisons. Checkpoints
are kept separate. A seed is the paired resampling unit; a trace is not a replicate.
"""
from review_tails import *
import argparse
BENCH=Z/'results/analysis/review/bench'
S=Z/'scripts'
PLAN=S/'review_5g_plan.json'
CFG=json.loads(PLAN.read_text())
def fetch(size):
 if size=='q15':
  for _,p,v,sha in pairs15('projection_5g_v1.tar.gz',['supplement']):
   task,_,sd,j=fields(p)
   yield (task,sd,j),v,sha
 else:
  for task in CFG['tasks']:
   for sd in CFG['seeds']:
    p=BENCH/f'projection_q30_{task}_{sd}.npz'
    m=json.loads(p.with_suffix('.json').read_text())
    assert m['size']==size and m['task']==task and m['seed']==sd
    assert m['entry']==digest((S/'review_5g_projection.py').read_bytes()) and m['protocol']==digest(PLAN.read_bytes())
    assert digest(p.read_bytes())==m['sha'] and m['gap']<1e-10
    with np.load(p,allow_pickle=False)as z:
     u={k:z[k]for k in z.files}
     for j in range(15):
      v={k:(x[j]if k in ('base_difference_bound','pred','reference','detail','usage')else x)for k,x in u.items()}
      yield (task,sd,j),v,m['sha']
def evaluate(size):
 id_ref={}
 for _,p,z,sha in (pairs30(["infer_cell"])if size=="q30"else pairs15("heldout_v1.tar.gz",["infer_cell"])):
  task,_,sd,j=fields(p)
  if j in [1,4,7,10,13,16]:
   key=(size,task,sd);v=[z[k]for k in ["identity","receiver","y"]]
   assert all(np.array_equal(a,b)for a,b in zip(id_ref.setdefault(key,v),v))
 assert len(id_ref)==18
 d={};r=[];pool=[];provenance=[];overlap=[]
 for k,v,sha in fetch(size):
  assert k not in d and v['version'].tolist()==[8,16,24] and v['bytes_per_version']==8432
  d[k]=({i:v[i]for i in v.keys()},sha)
 assert len(d)==270
 seen=set();active={}
 for _,p,z,sha in (pairs30(['main']) if size=='q30' else pairs15('main_panels_v1.tar.gz',['main'])):
  task,_,sd,j=fields(p);k=(task,sd,j)
  assert k not in seen;seen.add(k)
  a,psha=d[k];init,pro,lb=a['base_difference_bound'][13:].transpose(1,0,2)
  sc=z['outcome']
  assert str(z['outcome_columns']).startswith('loss delta reference_delta')
  assert sc.shape==(11,5,24,10)
  np.testing.assert_allclose(init,sc[:,4,:,0],rtol=0.,atol=2.e-10)
  assert np.max(pro+lb)<1e-8 and np.max(pro)<=0.
  joint=sc[:,4,:,1]
  assert np.max(joint)<=0.
  active[k]=(sha,joint,sc[-1,4,:,7])
  init=init.ravel();pro=pro.ravel();joint=joint.ravel()
  both=(joint<0)&(pro<0)
  pool.append(dict(model=size,task=task,seed=sd,link=j,n=len(init),original=init.sum(),
     ftc_total=-joint.sum(),local_total=-pro.sum(),local_better=(pro<joint).sum(),ftc_better=(joint<pro).sum(),
     local_gain=(pro<0).sum(),ftc_gain=(joint<0).sum(),local_loss=(pro>0).sum(),ftc_loss=(joint>0).sum(),
     joint_gain=both.sum(),ftc_only=((joint<0)&(pro==0)).sum(),local_only=((pro<0)&(joint==0)).sum(),
     ftc_joint=-joint[both].sum(),local_joint=-pro[both].sum()))
 assert len(seen)==len(d)
 for _,p,z,sha in (pairs30(['infer_main']) if size=='q30' else pairs15('heldout_v1.tar.gz',['infer_main'])):
  task,_,sd,j=fields(p);k=(task,sd,j)
  v,h=d.pop(k)
  assert np.array_equal(z['identity'],id_ref[(size,task,sd)][0])
  assert np.array_equal(z['receiver'],id_ref[(size,task,sd)][1])
  assert np.array_equal(z['y'],id_ref[(size,task,sd)][2])
  assert z['methods'].tolist()==RULES+['complete'] and z['version'].tolist()==[8,16,24]
  for a in ('y','receiver','identity'):
   if a in v:assert np.array_equal(v[a],z[a])
  if 'reference'in v:assert np.array_equal(v['reference'],z['preds'][:,0])
  provenance.append(dict(model=size,task=task,seed=sd,link=j,base=active[k][0],inference=sha,projection=h))
  for ix,t in enumerate([8,16,24]):
   pk=dict(panel='gnb',model=size,task=task,seed=sd,link=j,deadline=-1,version=t)
   detail=np.concatenate([z['detail'][ix,:5],v['detail'][ix,None]])
   pred=np.concatenate([z['preds'][ix,:5],v['pred'][ix,None]])
   base,change,_=v['base_difference_bound'][t-1]
   np.testing.assert_allclose(detail[0,:,0],base,rtol=0.,atol=2.e-10)
   np.testing.assert_allclose(detail[-1,:,0],base+change,rtol=0.,atol=2.e-10)
   if t>=14:np.testing.assert_allclose(detail[4,:,0]-base,active[k][1][t-14],rtol=0.,atol=2.e-10)
   if t==24:
    radio=active[k][-1];assert np.all((radio>=0)&(radio<1024))
    for i in range(24):
     acc=detail[:,i,2]/detail[:,i,3]*100
     loss=detail[:,i,0]
     assert np.all(loss[[4,5]]<=loss[0])
     overlap.append(dict(model=size,task=task,seed=sd,link=j,client=i,n=int(detail[0,i,3]),mask=int(radio[i]),received=int(radio[i]).bit_count(),ftc_lower=loss[4]<loss[0],
           local_lower=loss[5]<loss[0],abs_diff=loss[4]-loss[5],original=loss[0],ftc=loss[4],local=loss[5],
           original_acc=acc[0],ftc_acc=acc[4],local_acc=acc[5],fewer_ftc=int(acc[4]<acc[0]),fewer_ref=int(acc[5]<acc[0]),
           more_ftc=int(acc[4]>acc[0]),more_ref=int(acc[5]>acc[0]),cases=1))
   r.extend(client_eval(pk,v['y'],v['receiver'],pred,RULES+['local_projection'],detail[:,:,0],detail))
 assert not d and len(r)==270*3*6
 return r,pool,provenance,overlap
def main(sizes):
 frames=[evaluate(size)for size in sizes]
 obs,events,prov,match=[pd.DataFrame(sum(part,[]))for part in zip(*frames)]
 for m in ['tail_acc','min_acc','tail3_acc']:
  base=obs[obs.method=='baseline'].set_index(INDICES)[m]
  obs['delta_'+m.replace('_acc','')]=obs[m]-obs.set_index(INDICES).index.map(base).astype(float)
 obs['task_tail_drop']*=100
 assert not obs.duplicated(INDICES+['method']).any()
 pool=summarize(obs,['model','version','method'])
 tab=events.drop(columns=['seed','link']).groupby('model').sum(numeric_only=True)
 print(tab.round(2).to_string())
 print(pool.query("version==24 and method in ['baseline','local_projection','fedtwincast']")[['model','method','accuracy','delta','mean_client_f1','delta_tail','more','less','param_up','param_down']].round(4).to_string(index=False))
 from review_support import confidence
 assert len(match)==6480*len(sizes) and not match.duplicated(['model','task','seed','link','client']).any()
 final=[]
 for model,x in match.groupby('model'):
  for key,y in [('all',x),('both',x[x.ftc_lower&x.local_lower]),('ftc_only',x[x.ftc_lower&~x.local_lower]),('local_only',x[~x.ftc_lower&x.local_lower]),('neither',x[~x.ftc_lower&~x.local_lower])]:
   by=y.groupby('seed')[['cases','fewer_ftc','fewer_ref']].sum()
   lo,hi=confidence(by)if len(by)==6 and key in ['all','both']else(np.nan,np.nan)
   if not len(y):continue
   final.append(dict(model=model,overlap=key,cases=len(y),fewer_ftc=y.fewer_ftc.sum(),fewer_ref=y.fewer_ref.sum(),
      more_ftc=y.more_ftc.sum(),more_ref=y.more_ref.sum(),conditional_diff=100*(y.fewer_ftc-y.fewer_ref).mean(),ci_low=lo,ci_high=hi,
      mean_error_difference=y.abs_diff.mean(),mean_acc_difference=(y.ftc_acc-y.local_acc).mean(),ftc_ahead=(y.ftc_acc>y.local_acc).sum(),local_ahead=(y.ftc_acc<y.local_acc).sum()))
 result=pd.DataFrame(final)
 print(result.query("overlap in ['all','both']")[['model','overlap','cases','fewer_ftc','fewer_ref','conditional_diff','ci_low','ci_high']].round(3).to_string(index=False))
 if len(sizes)==2:
  save(result,'gnb_support');save(match,'gnb_devices')
  for name,frame in [('gnb_provenance',prov),('gnb_clients',obs),('gnb_pool',pool),('gnb_tasks',summarize(obs,SETTINGS+['method'])),
                     ('gnb_pairs',compare(obs)),('gnb_events',events),('gnb_parameters',tab.reset_index())]:
   save(frame,name)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--models',nargs='+',choices=CFG['sizes'],default=CFG['sizes'])
 main(p.parse_args().models)
