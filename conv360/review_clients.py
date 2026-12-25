from paired_links import ARMS,get
import csv,hashlib,io,json,tarfile
from pathlib import Path
import pandas as pd,numpy as np
Z=Path(__file__).resolve().parent; R=Z.parent; Q=R/'repl24'/'results'
A=Z/'tables'/'review'; A.mkdir(exist_ok=True)
def digest(b):return hashlib.sha256(b).hexdigest()
def pairs15(archive,specs):
 idx={r['relative_path']:r for r in csv.DictReader((R/'evidence/archive_index.csv').open(encoding='utf-8-sig'))}
 with tarfile.open(R/'results'/archive,mode='r|gz') as items:
  for e in items:
   k=e.name
   if not k.endswith('.npz') or not k.startswith('tasks/') or k.split('/')[2] not in specs:continue
   rec=idx[k];b=items.extractfile(e).read()
   assert rec['verified_archive']==archive and digest(b)==rec['remote_sha256']
   with np.load(io.BytesIO(b),allow_pickle=False)as v:yield 'q15',k,v,rec['remote_sha256']
def pairs30(specs):
 for task in ('massive','clinc','banking'):
  idx=json.loads((Q/f'lt_{task}.json').read_text(encoding='utf-8-sig'))['entries']
  with tarfile.open(Q/f'lt_{task}.tar') as items:
   for e in items:
    k=e.name
    if not k.endswith('.npz') or not k.startswith('large/') or k.split('/')[2] not in specs:continue
    size,sha=idx[k];b=items.extractfile(e).read()
    assert len(b)==size and digest(b)==sha
    with np.load(io.BytesIO(b),allow_pickle=False)as v:yield 'q30',k,v,sha
def fields(k):
 _,task,part,name=k.split('/')
 sd,ix=map(int,name[:-4].split('_'))
 return task,part,sd,ix
def save(x,name):
 p=A/(name+'.csv')
 x.to_csv(p.with_suffix('.new'),encoding='utf-8-sig',index=False,float_format='%.13g')
 p.with_suffix('.new').replace(p)
def tail(a,s=.1):
 n=len(a);mass=n*s;w=np.ones(n)
 cut=np.sort(a)[int(np.ceil(mass))-1]
 w[a>cut]=0;w[a==cut]=(mass-(a<cut).sum())/(a==cut).sum()
 assert abs(w.sum()-mass)<1e-8
 return w/mass
RULES=['baseline','mean','full','singleton','fedtwincast']
N=24
def client_eval(pk,y,who,prob,names,ps,dp=None,ref=None,bytes_=None):
 y=np.asarray(y,dtype=int);who=np.asarray(who,dtype=int);prob=np.asarray(prob,dtype=int)
 assert (who>=0).all() and who.max()==N-1
 k={'clinc':150,'banking':77,'massive':60}[pk['task']]
 assert max(y.max(),prob.max())<k and min(y.min(),prob.min())>=0
 L=len(names);offset=np.arange(L)[:,None]*N*k+who[None]*k
 cnt=np.bincount(who*k+y,minlength=N*k).reshape(N,k)
 mask=cnt>0
 def tally(x,sel=None):
  flat=x.ravel() if sel is None else x[sel]
  return np.bincount(flat,minlength=L*N*k).reshape(L,N,k)
 hit=prob==y
 pos=tally(offset+prob)
 tp=tally(offset+prob,hit)
 fix=tally(offset+prob,hit&~hit[0]).sum(-1)
 brk=tally(offset+y,~hit&hit[0]).sum(-1)
 sz=cnt.sum(1);correct=tp.sum(-1)
 assert (sz.max()-sz.min()<=1 or pk.get("panel")=="skew") and sz.min()>0 and (fix-brk==correct-correct[0]).all()
 if dp is not None:
  assert np.array_equal(dp[:,:,2],correct) and np.all(dp[:,:,3]==sz)
 ac=correct*100/sz
 f=200*tp/np.maximum(pos+cnt,1)
 f1=(f*mask).sum(-1)/mask.sum(1)
 mac=(200*tp.sum(1)/np.maximum(pos.sum(1)+cnt.sum(0),1))[:,cnt.sum(0)>0].mean(1)
 micro=correct.sum(-1)*100/sz.sum()
 if ref is not None:
  np.testing.assert_allclose(micro,100*ref[:,0],atol=1e-10)
  np.testing.assert_allclose(mac,100*ref[:,1],atol=1e-10)
  assert np.array_equal(fix.sum(1),ref[:,2]) and np.array_equal(brk.sum(1),ref[:,3])
 assert ps.shape==(L,N) and np.all(ps>=0) and np.all(np.isfinite(ps))
 diff=ps-ps[0]
 assert np.max(diff[4])<=1e-10,(pk,np.max(diff[4]))
 w0=tail(ac[0]);bottom=ac@w0
 y0=correct-correct[0];gains=100*y0/sz
 down=y0<0
 for j,m in enumerate(names):
  d=diff[j];u=down[j];df=gains[j]
  better=d<0;worse=d>0
  if m=='complete':
   assert np.all(ps[j]==0)
  if m=='fedtwincast':assert not worse.any(),(pk,d.max())
  assert (y0[j]>=-correct[0]).all() and (y0[j]<=sz-correct[0]).all()
  assert (fix[j]+brk[j]<=sz).all()
  yield dict(**pk,method=m,bytes=bytes_[m]if bytes_ else np.nan,n=N,n_test=int(sz.sum()),
    accuracy=micro[j],task_f1=mac[j],client_acc=ac[j].mean(),min_acc=ac[j].min(),tail_acc=tail(ac[j])@ac[j],
    tail3_acc=np.sort(ac[j])[:3].mean(),base_tail_acc=bottom[j],fixed_tail_delta=bottom[j]-bottom[0],
    mean_client_f1=f1[j].mean(),full_label_f1=f[j].mean(),tail_client_f1=tail(f1[j])@f1[j],
    delta=100*y0[j].sum()/sz.sum(),client_delta=df.mean(),f1_delta=(f1[j]-f1[0]).mean(),
    param_mean=ps[j].mean(),param_base=ps[0].mean(),param_delta=d.mean(),param_down=better.sum(),param_up=worse.sum(),
    more=(df>0).sum(),less=u.sum(),less05=(200*y0[j]<-sz).sum(),less1=(100*y0[j]<-sz).sum(),
    clients_fixed=int(fix[j].sum()),clients_broken=int(brk[j].sum()),worst_drop=max(0.,-df.min()),
    reduce_correct=int((better&(df>0)).sum()),reduce_wrong=int((better&u).sum()),hurt_correct=int((worse&(df>0)).sum()),
    hurt_wrong=int((worse&u).sum()),same_wrong=int(((d==0)&u).sum()),paired_up_joint=int((u&~down[4]).sum()),
    paired_down_joint=int((~u&down[4]).sum()),sample_harm=float(np.maximum(-df,0).mean()),
    task_tail_drop=float((w0*u).sum()),f1_down=(f1[j]<f1[0]-1e-12).sum())
def primary():
 out=[];refs=[]
 specs=('infer_main','infer_cell')
 cells=pd.read_csv(R/'evidence/analysis/cell_profiles.csv')
 lookup={int(r.profile):r for r in cells.query("task=='massive' and method=='fedtwincast'").itertuples()}
 assert len(lookup)==18
 for iter_ in [pairs15('heldout_v1.tar.gz',specs),pairs30(specs)]:
  for sz,p,z,sha in iter_:
   task,kind,sd,ix=fields(p);area='cell'if kind=='infer_cell'else 'gnb'
   refs.append((sz,p,sha))
   ms=z['methods'].tolist()
   assert ms[:5]==RULES and ms[-1]=='complete' and list(z['version'])==[8,16,24]
   du=z['detail'];pr=z['preds'];su=z['summary']
   assert (pr[0,:5]==pr[0,0]).all()
   y=z['y'];who=z['receiver'];idx=np.random.default_rng(1789).permutation(len(y));assert np.all(who[idx]==np.arange(len(y))%24)
   tim=-1;wire=None
   if area=='cell':
    r=lookup[ix];tim=int(r.deadline)
    wire=dict(baseline=8432,local_projection=8432,svd_rs=9584,mtdc_rs=9584,tq_mse=9264,complete=np.nan,
              **{m:r.mean_wire_b for m in RULES[1:]})
   for i,t in enumerate([8,16,24]):
    pk=dict(panel=area,model=sz,task=task,seed=sd,link=ix,deadline=tim,version=t)
    out.extend(client_eval(pk,y,who,pr[i],ms,du[i,:,:,0],du[i],su[i],wire))
 assert len(refs)==6*6*33
 save(pd.DataFrame(refs,columns=['model','path','sha']),'test_files')
 return out
def longrun():
 out=[]
 for arm,d in ARMS.items():
  q=Z/'results'/d
  ps=sorted(q.glob('*/*/transfer/s*_p??.npz' if arm=='original'else '*/*/s*_p??.npz'));assert len(ps)==540
  for f in ps:
   with get(f)as t:
    y=t['ty'];who=np.empty(len(y),int)
    who[np.random.default_rng(1789).permutation(len(y))]=np.arange(len(y))%24
    pk=dict(panel=arm,model=str(t['model']),task=str(t['task']),seed=int(t['seed']),link=int(t['panel']),deadline=-1,version=360)
    assert t['method'].tolist()==RULES and not t['unresolved'].any()
    out.extend(client_eval(pk,y,who,t['last'],RULES,t['loss'][-1]))
  print(arm,len(out),flush=True)
 return out
def overlap():
 v=[]
 for it in (pairs15('main_panels_v1.tar.gz',['main']),pairs30(['main'])):
  for size,p,z,sha in it:
   task,part,sd,ix=fields(p)
   dx=z['outcome'][:,:,:,1].transpose(1,0,2)
   assert dx.shape==(len(RULES),11,N) and np.isfinite(dx).all() and np.all(dx[0]==0) and np.max(dx[4])<=0
   good=dx<0;bad=dx>0
   for j,m in enumerate(RULES):
    v.append(dict(model=size,task=task,seed=sd,link=ix,method=m,n=dx[j].size,helped=good[j].sum(),hurt=bad[j].sum(),
      both=(good[j]&good[4]).sum(),extra=(~good[j]&good[4]).sum(),foregone=(good[j]&~good[4]).sum(),relief=(bad[j]&good[4]).sum(),
      sum_decrease=-dx[j][good[j]].sum(),sum_increase=dx[j][bad[j]].sum(),net=-dx[j].sum(),peak=dx[j].max(),sha=sha))
 d=pd.DataFrame(v)
 keys=['model','task','seed','link']
 assert len(d)==2*3*6*15*len(RULES) and not d.duplicated(keys+['method']).any()
 assert d.groupby(keys).method.nunique().eq(len(RULES)).all()
 assert d.n.eq(11*N).all() and (d.helped+d.hurt).le(d.n).all()
 assert (d.both+d.foregone).eq(d.helped).all()
 reference=d[d.method=='fedtwincast'].set_index(keys).helped
 assert np.array_equal(d.both+d.extra,reference.reindex(pd.MultiIndex.from_frame(d[keys])))
 assert d.relief.le(d.extra).all() and d.relief.le(d.hurt).all()
 scale=d.sum_decrease+d.sum_increase
 assert ((d.net-(d.sum_decrease-d.sum_increase)).abs()<=1e-12*(1+scale)).all()
 w=d.groupby('method',sort=False).sum(numeric_only=True).reset_index()
 print(w[['method','helped','hurt','both','extra','foregone','sum_decrease','sum_increase','net']].to_string(index=False))
 assert set(w.method)==set(RULES) and w.n.nunique()==1
 assert (w.both+w.foregone).eq(w.helped).all()
 assert (w.both+w.extra).eq(w.loc[w.method=='fedtwincast','helped'].item()).all()
 save(d,'opportunity_panel')
 f=d.groupby(['model','task','method'],sort=False).sum(numeric_only=True).reset_index()
 for e,name in [(f,'opportunity_by_task'),(w,'opportunity_total')]:
  save(e.drop(columns=['seed','link']),name)
if __name__=='__main__':
 overlap()
 d=pd.DataFrame(primary()+longrun())
 assert len(d)==(18*10+15*6)*3*36+10800
 assert not d.duplicated(['panel','model','task','link','seed','version','method']).any()
 save(d,'paired_outcomes')
 a=d.query("panel=='cell' and version==24 and deadline==30 and model=='q15'")
 print(a.groupby(['method','task']).accuracy.mean().unstack().round(3))
 print(d.query("method=='fedtwincast'").groupby(['panel','version'])[['n','param_up','param_down','less','more','reduce_wrong']].sum())
