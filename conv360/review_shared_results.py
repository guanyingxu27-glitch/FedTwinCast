"""Per-receiver replay on fixed outputs, plus two allocation sensitivities.
Never treat the six links, the 24 receivers, overlapping requests or the
post hoc partitions as independent seeds. No fitting or method selection.
"""
from review_tails import *
from review_comm import SD,benchmeta
def hashfile(f):return digest(f.read_bytes())
def gather():
 origin=read('paired_outcomes').query("panel=='cell' and deadline==30 and version==24").copy()
 ix=['model','task','seed','link','method']
 old=origin.set_index(ix).sort_index()
 assert len(origin)==2160 and not old.index.has_duplicates
 events=[];log=[];units=[];checking={}
 for model,task,sd in itertools.product(['q15','q30'],['massive','banking','clinc'],range(62001,62007)):
  code=f'{model}_{task}_{sd}'
  input_id='task30_'+code
  locked=SD/(input_id+'.npz');output=SD/('sharedtest_'+code+'.npz')
  info=benchmeta(output.stem)
  assert hashfile(output)==info['sha'] and hashfile(locked)==info['source']==benchmeta(input_id)['sha']
  for key,fn in [('protocol','review_shared_plan.json'),('entry','review_shared.py'),('plan','review_plan.json')]:
   assert info[key]==hashfile(Z/'scripts'/fn)
  assert code=='{}_{}_{}'.format(info['model'],info['task'],info['seed'])
  with np.load(output,allow_pickle=False)as f:
   y=f['label'];random=f['original'];skew=f['skew']
   names=f['methods'].tolist();errs=f['error'];profiles=f['profile']
   pred=f['pred'];ids=f['factors']
  assert names==RULES+['local_projection','svd_rs','mtdc_rs','tq_mse','complete']
  assert pred.shape==(6,10,24,len(y)) and list(profiles)==[1,4,7,10,13,16]
  assert info['tested']==len(y)*60 and info['scored']==pred.size
  assert info['unique_counts']==[len(np.unique(v))for v in ids]
  assert pred.max()<{'massive':60,'banking':77,'clinc':150}[task] and np.bincount(skew,minlength=24).min()>=1
  if (task,sd) in checking:
   yy,rr,ss=checking[task,sd]
   assert all(np.array_equal(a,b) for a,b in zip((yy,rr,ss),(y,random,skew)))
  else:checking[task,sd]=(y,random,skew)
  with np.load(locked,allow_pickle=False)as f:
   assert np.array_equal(y,f['y']) and np.array_equal(random,f['who'])
   for j,p in enumerate(profiles):assert np.array_equal(pred[j][:,random,np.arange(len(y))],f[f'p{p}'])
  for j,p in enumerate(profiles):
   aux=dict(model=model,task=task,seed=sd,link=p,deadline=30,version=24)
   wire=old.loc[(model,task,sd,p)].bytes.to_dict()
   for part,assignment in [('balanced',random),('common',None),('skew',skew)]:
    if part=='common':
     who=np.repeat(np.arange(24),len(y));gold=np.tile(y,24);op=pred[j].reshape(10,-1)
    else:
     who=assignment;gold=y;op=pred[j][:,who,np.arange(len(y))]
    pk=dict(panel=part,**aux)
    events.extend(client_eval(pk,gold,who,op,names,errs[j],bytes_=wire))
    # Integer counts give exact paired gains, fixes and breaks; avoid floating point ties.
    for u in range(24):
     take=who==u;hit=op[:,take]==gold[take];n=hit.shape[1]
     acc=hit.sum(-1);nclass=len(np.unique(gold[take]))
     fixed=(hit&~hit[0]).sum(-1);brk=(~hit&hit[0]).sum(-1)
     assert np.array_equal(fixed-brk,acc-acc[0])
     for l,method in enumerate(names):
      units.append((part,model,task,sd,p,u,method,n,nclass,acc[l],acc[0],fixed[l],brk[l],errs[j,l,u],errs[j,0,u]))
  log.append(dict(model=model,task=task,seed=sd,shared_file=output.name,verified=info['tested'],scored=info['scored'],
             n=len(y),skew_min=np.bincount(skew).min(),skew_max=np.bincount(skew).max(),unique=sum(info['unique_counts']),
             elapsed=info['seconds'],peak=info['peak'],rss=info['rss_kib'],result_sha=info['sha'],input_sha=info['source']))
  print('checked',code,flush=True)
 df=pd.DataFrame(events);logs=pd.DataFrame(log)
 units=pd.DataFrame(units,columns=['panel','model','task','seed','link','receiver','method','size','classes','correct','original','fix','broken','error','ref_error'])
 test=df.query("panel=='balanced'").set_index(ix).sort_index()[old.columns]
 assert old.index.equals(test.index)
 for col in old:
  if col!='panel':np.testing.assert_allclose(old[col],test[col],rtol=1e-10,atol=1e-9,equal_nan=True,err_msg=col)
 return df,logs,units
def tables(df,logs,u):
 for m in ['tail_acc','min_acc','tail3_acc']:
  baseline=df[df.method.eq('baseline')].set_index(INDICES)[m]
  df['delta_'+m.replace('_acc','')]=df[m]-df.set_index(INDICES).index.map(baseline).astype(float)
 df['task_tail_drop']*=100
 assert all(df.groupby(['panel','model','method']).n.sum()==2592) and len(df)==6480
 assert len(u)==155520
 summary=expand(df);byseed=summarize(df,SETTINGS+['seed','method'])
 dif=compare(df)
 u['drop']=100*(u.original-u.correct)/u['size']
 u['rel_reduction']=100*(u.ref_error-u.error)/u.ref_error.replace(0,np.nan)
 u['acc']=100*u.correct/u['size']
 u['decline']=u['drop']>0
 u['worse_param']=u.error>u.ref_error
 u['reward']=u.error<u.ref_error
 u['difference']=u.correct-u.original
 u['mixed_error']=(u.error<u.ref_error)&(u.correct<u.original)
 u['correctness_flip']=(u['fix']+u.broken)>0
 s=u.groupby(['panel','model','task','method']).agg(total=('seed','size'),maxdrop=('drop','max'),
       min_accuracy=('acc','min'),fewer_correct=('decline','sum'),any_correctness_flip=('correctness_flip','sum'),
       param_better=('reward','sum'),param_worse=('worse_param','sum'),discordant=('mixed_error','sum'),
       median_reduction=('rel_reduction','median'),mean_reduction=('rel_reduction','mean'),
       net=('difference','sum'),fix=('fix','sum'),broken=('broken','sum'),
       mean_n=('size','mean'),min_n=('size','min'),max_n=('size','max')).reset_index()
 for k,x in [('sources',logs),('outcomes',df),('seed',byseed),('totals',summary),('paired',dif),('devices',u),('diagnostics',s)]:
  save(x,'shared_'+k)
 print('matched',logs.verified.sum(),'total',logs.scored.sum())
 show=summary.query("model!='all' and task=='all' and method=='fedtwincast'")
 print(show[['panel','model','n','param_down','param_up','more','less','less05','less1','peak_drop','client_delta','delta_tail','delta_min','f1_delta']].round(4).to_string(index=False))
if __name__=='__main__':tables(*gather())
