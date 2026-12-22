"""Match all previously evaluated deadlines to the original archived predictions, then report 5 windows.
Analysis only. No model execution. Six seeds, with the same link and endpoint joins.
"""
from review_tails import *
import argparse
S=Z/'scripts';D=Z/'results/analysis/review/bench'
spec=S/'review_window_plan.json'
def digest_file(p):return digest(p.read_bytes())
protocol=json.loads(spec.read_text())
def get_new(p):
 meta=json.loads(p.with_suffix('.json').read_text())
 assert meta['sha']==digest_file(p)and meta['window']==digest_file(spec)and meta['plan']==digest_file(S/'review_plan.json')
 with np.load(p,allow_pickle=False) as f:a={k:f[k]for k in f}
 return meta,a
Q,T,MS,seeds,names=(protocol[k]for k in ['models','tasks','windows','seeds','methods'])
def links():
 d,m=get_new(D/'window_recipe.npz')
 assert d['code']==digest_file(S/'review_window_data.py')
 assert m['mask'].shape==(30,24,24,10) and not set(np.unique(m['mask']))-{0,1}
 assert np.array_equal(m['link'],np.repeat(np.arange(6),5))
 assert np.array_equal(m['ms'],np.tile(MS,6))and (np.diff(m['mask'].reshape(6,5,24,24,10),axis=1)>=0).all()
 q=m['fees']
 assert (q[:,0]==24*(8432+41*24+40)).all()and (q[:,4]==360).all()and(q[:,5]<=128).all()
 assert np.allclose(m['prior'].sum(-1),1)
 z=[]
 for (i,n,ms)in zip(range(30),m['link'],m['ms']):
  h=m['mask'][i]
  z.append(dict(link=n,deadline=ms,late=100*(1-h.mean()),late24=100*(1-h[:,-1].mean()),
   eligible=(h[:,-1].sum(-1)>0).sum(),full=(h[:,-1].sum(-1)==10).sum(),wire=q[i,:5].sum(),payload=q[i,1:5].sum(),paid=q[i,2],peak=q[i,5]))
 return m,pd.DataFrame(z)
def gather(audit=False,models=Q):
 panel,exposure=links()
 docs=[];components=[];runinfo=[];keys=[];observed={}
 for model,task,seed in itertools.product(models,T,seeds):
  name=f'{model}_{task}_{seed}'
  fp=D/f'window_{name}.npz'
  if audit and not fp.is_file():continue
  meta,n=get_new(fp);keys.append((model,task,seed))
  assert meta['entry']==digest_file(S/'review_window.py') and meta['recipe']==digest_file(D/'window_recipe.npz')
  assert meta['source']==digest_file(D/f'task30_{name}.npz')
  assert (meta['model'],meta['task'],meta['seed'])==(model,task,seed)
  assert n['method'].tolist()==names and n['detail'].shape==(30,6,24,4)
  assert np.array_equal(n['link'],panel['link'])and np.array_equal(n['ms'],panel['ms'])
  assert (n['detail'][:,4:6,:,0]<=n['detail'][:,:1,:,0]).all()
  assert n['changed'].shape==(30,6,24)and not n['changed'][:,0].any()
  assert not (n['changed'] & (panel['mask'][:,:,23].sum(-1)==0)[:,None,:]).any()
  runinfo.append(dict(model=model,task=task,seed=seed,seconds=meta['seconds'],sha=meta['sha'],source=meta['source'],entries=18,peak=meta['peak']))
  for i,r in exposure.iterrows():
   link=int(r.link);ms=int(r.deadline)
   key=dict(panel="cell",model=model,task=task,seed=seed,link=link,deadline=ms,version=24)
   if ms in protocol['match']:
    p=3*link+protocol['match'].index(ms)
    observed[model,task,seed,p]=[n['pred'][i],n['detail'][i],n['y'],n['who'],n['idx']]
   amounts={t:8432 if t in ('baseline','local_projection') else int(r.wire)/24 for t in names}
   events=list(client_eval(key,n['y'],n['who'],n['pred'][i],names,n['detail'][i,:,:,0],dp=n['detail'][i],bytes_=amounts))
   for j,e in enumerate(events):
    docs.append(e)
    got=panel['mask'][i,:,-1].sum(-1)
    assert (n['detail'][i,j,got==0,2]==n['detail'][i,0,got==0,2]).all()
    for k,sub in [('all',got>=0),('any',got>0),('some',(got>0)&(got<10)),('complete',got==10),('none',got==0)]:
     base=n['detail'][i,0,sub];a=n['detail'][i,j,sub]
     components.append(dict(**key,method=names[j],group=k,n=sub.sum(),receiver_changes=n['changed'][i,j,sub].sum(),
          parameter_better=(a[:,0]<base[:,0]).sum(),parameter_worse=(a[:,0]>base[:,0]).sum(),
          accuracy_down=(a[:,2]<base[:,2]).sum(),accuracy_up=(a[:,2]>base[:,2]).sum(),correct_delta=(a[:,2]-base[:,2]).sum()))
 if not docs:return
 print('validated',len(keys),'of',18*len(models))
 for model,gen in zip(Q,[pairs15('heldout_v1.tar.gz',['infer_cell']),pairs30(['infer_cell'])]):
  if model not in models:continue
  for q,k,z,sha in gen:
   task,part,seed,p=fields(k)
   if (q,task,seed)not in keys:continue
   expected=observed.pop((q,task,seed,p))
   assert z['methods'].tolist()[:6]==names and z['version'][-1]==24
   for j,(a,b)in enumerate(zip(expected,(z['preds'][-1,:6],z['detail'][-1,:6],z['y'],z['receiver'],z['identity']))):
    if j==1:np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-10,err_msg=k)
    else:assert np.array_equal(a,b),(j,k)
 assert not observed
 print('old v24 receiver predictions match for',18*len(keys),'panels at 25/30/40 ms')
 a=pd.DataFrame(docs);decomp=pd.DataFrame(components)
 d=read('paired_outcomes').query("panel=='cell' and version==24").copy()
 fields0=INDICES+['method']
 j=a[a.deadline.isin(protocol['match'])].copy()
 j['link']=3*j.link+j.deadline.map(dict(zip(protocol['match'],range(3))))
 x=j.set_index(fields0);y=d.set_index(fields0).loc[x.index]
 assert x.index.equals(y.index)and not x.index.has_duplicates
 for v in x.columns:np.testing.assert_allclose(y[v],x[v],rtol=1e-9,atol=1e-8,err_msg=v)
 if audit or len(models)!=2:return
 assert len(keys)==36 and len(a)==6480 and len(decomp)==32400
 for name in ['tail_acc','min_acc','tail3_acc']:
  origin=a[a.method.eq('baseline')].set_index(INDICES)[name]
  a['delta_'+name.replace('_acc','')]=a[name]-a.set_index(INDICES).index.map(origin).astype(float)
 a['task_tail_drop']*=100
 assert not a.duplicated(fields0).any()
 summary=summarize(a,['model','deadline','method'])
 assert len(summary)==60 and summary.n.eq(2592).all()
 fields1=['model','deadline','method','group']
 g=decomp.groupby(fields1,as_index=False)[['n','receiver_changes','parameter_better','parameter_worse','accuracy_down','accuracy_up','correct_delta']].sum()
 check=g[g.group=='all'].merge(summary,on=['model','deadline','method'],suffixes=['_a',''])
 for x,y in [('n_a','n'),('accuracy_down','less'),('accuracy_up','more'),('parameter_worse','param_up'),('parameter_better','param_down')]:assert check[x].equals(check[y])
 for x in ['accuracy_down','accuracy_up','parameter_better','parameter_worse','receiver_changes']:
  g[x+'_pct']=100*g[x]/g.n.replace(0,np.nan)
 pairs=compare(a)
 for k,x in [('sources',pd.DataFrame(runinfo)),('exposure',exposure),('outcomes',a),('summary',summary),
       ('by_task',summarize(a,['model','task','deadline','method'])),('scope',g),('components',decomp),('contrasts',pairs),
       ('seeds',summarize(a,['model','deadline','method','seed']))]:save(x,'window_'+k)
 print(summary[summary.method.isin(names[-2:])][['model','deadline','method','less','more','param_down','param_up','delta_tail','sample_harm']].round(4).to_string(index=False))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--models',nargs='+',choices=Q,default=Q);p.add_argument('--audit',action='store_true')
 z=p.parse_args();gather(z.audit,z.models)
