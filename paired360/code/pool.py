if not __debug__:raise SystemExit('Run with assertions enabled')
import itertools,hashlib,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
base=Path(__file__).resolve().parents[1]
test='--interim' in sys.argv
tab=base/('work/diagnostics' if test else 'tables')
tab.mkdir(parents=True,exist_ok=True)
spec=json.loads((base/'code/protocol.json').read_bytes())
names=spec['methods'];assert names[2]=='FedTwinCast'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
masks=base/'evidence/masks360.npz'
assert sha(masks)==spec['masks']
with np.load(masks) as f:
 radio=f['observed'].transpose(0,2,1,3);family=[k.split('_')[0] for k in f['hardware']];fees=f['feedback'].T
assert radio.shape==(15,360,24,10) and fees.shape==(360,15)
nrx=radio.sum(3)
run=np.zeros_like(nrx);longest=run.copy()
for bits in radio.transpose(3,0,1,2):
 run=(run+1)*(bits==0)
 longest=np.maximum(longest,run)
prior=np.zeros_like(nrx)
for j in range(1,360):prior[:,j]=(prior[:,j-1]+1)*(nrx[:,j-1]==0)
rate=(3600-nrx.sum(1))/3600
level=np.minimum(3,np.floor(rate*4).astype(int))
order=['Original','Single','FedTwinCast','Local projection']
assert order==names
marks=[('full',1,360),('before',1,13),('active',14,360),('terminal',360,360)]+[(f'p{j+1}',60*j+1,60*j+60) for j in range(6)]
all_runs=list(itertools.product(spec['models'],spec['tasks'],spec['seeds'],range(15)))
paths=[]
for size,task,sd,panel in all_runs:
 p=base/'work'/f'{size}_{task}_{sd}_{panel:02d}.npz'
 if p.exists():paths.append((size,task,sd,panel,p))
assert len(paths)>0 and (test or len(paths)==540)
def save(name,frame,z=False):
 file=tab/(name+'.csv'+('.gz' if z else ''))
 frame.to_csv(file,index=False,compression={'method':'gzip','mtime':0} if z else None,float_format='%.14g')
def metrics(v,p,info):
 with np.load(v,allow_pickle=False)as f: loss=f['loss'];ce=f['ce'];eq=f['eq']

 with np.load(p,allow_pickle=False)as f:
  assert str(f['source'])==info['sha'] and str(f['code'])==sha(base/'code/reduce.py')
  z={k:f[k]for k in f.files if k not in ('source','code')}
 hit=z['hits'].astype('i4');reference=hit[:,0:1];ft=hit[:,2:3]
 n=z['n'].astype('i4');acc=hit/n;dx=hit-reference
 pp=100*dx/n;dd=100*(ft-hit)/n
 safe=loss<=loss[:,:1]
 equal=np.zeros_like(hit,dtype=int)
 equal[:,1]=eq[:,0];equal[:,3]=eq[:,1];equal[:,2]=1

 assert (loss[:,2]<=loss[:,0]).all()
 assert np.array_equal(z['fix']-z['add'],ft-hit)
 assert np.max(np.abs(ce[:,1]-ce[:,2])[eq[:,0]])<1e-4
 tot=np.broadcast_to(n,hit.shape)
 r=dict(exposure=np.ones(hit.shape,dtype='i2'),requests=tot,hits=hit,ce=ce,client_acc=100*acc,client_macro=100*z['f1'],
   err_weight=loss,dec=(dx<0),inc=(dx>0),dec1=(100*dx < -n),drop=np.maximum(-dx,0),gain=np.maximum(dx,0),
   corrected=z['corrected'],introduced=z['damaged'],positive=(loss<loss[:,:1]),harm=(~safe),
   both=(~safe)&(dx<0),down_despite_param_gain=(loss<loss[:,:1])&(dx<0),
   fixed=z['fix'],added=z['add'],changed=z['changed'],same_state=equal,
   better=(ft>hit),worse=(ft<hit),from_down=(dx<0)&(ft>=reference),to_down=(dx>=0)&(ft<reference),
   direct_gain=np.maximum(ft-hit,0),direct_loss=np.maximum(hit-ft,0),
   avoided_pp=dd,avoided_nll=ce-ce[:,2:3],net=ft-hit)
 a={k:val.sum(2)for k,val in r.items()}
 num=int(n.sum())
 a.update(versions=np.ones_like(a['ce']),worst=100*acc.min(2),bottom10=100*z['tail'],orig_bottom10=100*z['tail0'],
    macro=100*z['macro'],error_requests=(num-a['hits']))
 return r,a,pp,dd,loss
def assemble(d,output,extra):
 for j,method in enumerate(names):output.append(dict(**extra,method=method,**{key:val[j] for key,val in d.items()}))
def classify(panel,loss):
 got=nrx[panel];old=prior[panel];gap=longest[panel];active=np.broadcast_to(np.arange(1,361)[:,None]>=14,got.shape)
 for ix,tag in enumerate(['lt25','25to50','50to75','ge75']):yield 'loss',tag,np.broadcast_to((level[panel]==ix),got.shape)
 for tag,mask in [('all',got==10),('gap1to2',(gap>0)&(gap<=2)),('gap3to9',(gap>=3)&(gap<10)),('none',got==0)]:
  yield 'current',tag,mask
 for tag,mask in [('0',old==0),('1to2',(old==1)|(old==2)),('ge3',old>=3)]:yield 'prior',tag,mask
 for j in range(11):yield 'packets',str(j),got==j
 harm=loss[:,1]>loss[:,0]
 yield 'condition','single_harm',harm
 yield 'condition','single_nonharm',~harm
 yield 'condition','lp_improves_ftc_same',(loss[:,3]<loss[:,0])&(loss[:,2]==loss[:,0])
 yield 'condition','both_improve',(loss[:,3]<loss[:,0])&(loss[:,2]<loss[:,0])
 yield 'condition','ftc_improves_lp_same',(loss[:,2]<loss[:,0])&(loss[:,3]==loss[:,0])
 yield 'condition','neither',(loss[:,2]==loss[:,0])&(loss[:,3]==loss[:,0])
 yield 'condition','late_single_harm',active&harm
 yield 'condition','every6',np.broadcast_to(np.arange(1,361)[:,None]%6==0,got.shape)
by=[];cells={};times={};special=[];survivors=[];extra_turns=[]
for count,(size,task,sd,panel,p)in enumerate(paths):
 file=base/'evidence/results'/size/task/f's{sd}_p{panel:02d}.npz'
 info=json.loads(file.with_suffix('.json').read_bytes())
 assert sha(file)==info['sha'] and info['mode']=='archive_checked'
 meta=dict(model=size,task=task,seed=sd,panel=panel,hardware=family[panel])
 r,a,pp,dd,loss=metrics(file,p,info)
 assert np.all((loss[:,3]-loss[:,0])<=1e-12)
 kk=(size,task)
 if kk not in times:times[kk]={k:np.zeros_like(val,dtype=float) for k,val in a.items()}
 for k,val in a.items():times[kk][k]+=val
 for window,lb,ub in marks:
  ix=slice(lb-1,ub)
  d={k:val[ix].sum(0) for k,val in a.items()}
  d['max_drop']=np.maximum(0,-pp[ix].min((0,2)))
  d['max_direct_loss']=np.maximum(0,-dd[ix].min((0,2)))
  d['fee']=np.asarray([0,sum(fees[ix,panel]),sum(fees[ix,panel]),0])+8432*(ub-lb+1)
  d['any_dec']=r['dec'][ix].any(0).sum(-1)
  d['any_inc']=r['inc'][ix].any(0).sum(-1)
  d['only_inc']=(r['inc'][ix].any(0)&~r['dec'][ix].any(0)).sum(-1)
  d['ever_down_vs_arm']=r['worse'][ix].any(0).sum(-1)
  d['ever_up_vs_arm']=r['better'][ix].any(0).sum(-1)
  d['traces']=np.full(4,24)
  d['ever_param_gain']=(r['positive'][ix].any(0)&~r['harm'][ix].any(0)).sum(-1)
  d['runs']=np.ones(4,dtype=int)
  assemble(d,by,dict(**meta,window=window,first=lb,last=ub))
 for tag,selector in [('all',slice(None)),('every6',slice(5,None,6)),('active60',np.array([j-1 for j in range(14,361) if (j<=24 and j%3==0) or j%6==0])),('archive65',np.array([j-1 for j in range(1,361)if j==1 or (j<=24 and j%3==0)or j%6==0]))]:
  for j,name in enumerate(names):
   dec=r['dec'][selector,j]
   inc=r['inc'][selector,j]
   survivors.append(dict(**meta,window=tag,method=name,ever_down=int(dec.any(0).sum()),ever_up=int(inc.any(0).sum()),
         never_down_ever_up=int((~dec.any(0)&inc.any(0)).sum()),n=24,tests=dec.shape[0]))
 selected=np.nonzero(loss[:,1]>loss[:,0])
 for ix,c in zip(*selected):
  e=loss[ix,0,c]
  special.append(dict(**meta,t=int(ix+1),client=int(c),packets=int(nrx[panel,ix,c]),inc=loss[ix,1,c]-e,pct=100*(loss[ix,1,c]-e)/e,
   single_orig=r['hits'][ix,1,c]-r['hits'][ix,0,c],ftc_orig=r['hits'][ix,2,c]-r['hits'][ix,0,c],ftc_single=r['net'][ix,1,c],
   fixed=r['fixed'][ix,1,c],added=r['added'][ix,1,c],changed=r['changed'][ix,1,c],queries=r['requests'][ix,1,c],avoided_nll=r['avoided_nll'][ix,1,c]))

 group=list(classify(panel,loss))
 labels=[(cat,lab)for cat,lab,m in group]
 mat=np.stack([m.reshape(-1)for cat,lab,m in group]).astype('f8')
 names_r=list(r.keys())
 batch=mat@np.stack(list(r.values()),axis=-1).transpose(0,2,1,3).reshape(360*24,-1)
 batch=batch.reshape(len(labels),4,len(r))
 if kk not in cells:cells[kk]=np.zeros_like(batch)
 cells[kk]+=batch
 if count%90==89:print('Audited',count+1,flush=True)
sub=[];versions=[]
for (size,task),d in times.items():
 for j in range(360):assemble({k:v[j]for k,v in d.items()},versions,dict(model=size,task=task,t=j+1))
for (size,task),d in cells.items():
 for a1,(cat,lab)in enumerate(labels):
  assemble(dict(zip(names_r,d[a1].T)),sub,dict(model=size,task=task,kind=cat,level=lab))
df=pd.DataFrame(by)
for frame in [df]:
 assert (frame['hits']+frame['error_requests']==frame['requests']).all()
 assert (frame.net==frame.fixed-frame.added).all()
 assert (frame.net==frame.direct_gain-frame.direct_loss).all()
 assert np.all((frame.positive+frame.harm)<=frame.exposure)
save('trace_windows',df,True);save('stratum_totals',pd.DataFrame(sub))
save('by_version',pd.DataFrame(versions),True)
harm_columns='model task seed panel hardware t client packets inc pct single_orig ftc_orig ftc_single fixed added changed queries avoided_nll'.split()
events=pd.DataFrame(special,columns=harm_columns)
assert len(events)==df.loc[(df.method=='Single')&(df.window=='active'),'harm'].sum()
save('single_harm',events)
save('long_trajectories',pd.DataFrame(survivors),True)
d=df[df.window=='active'].groupby('method').sum(numeric_only=True)
print(d[['exposure','requests','positive','harm','fixed','added','net','dec','drop','any_dec','ever_param_gain']].to_string())
if not test:
 assert d.loc['Single','harm']==len(special)
 assert (d.positive+d.harm<=d.exposure).all()

 assert (d.exposure==len(paths)*spec['clients']*(spec['rounds']-13)).all()

 assess=pd.DataFrame(survivors).query("method=='FedTwinCast'").set_index(['model','task','seed','panel','window']).sort_index()
 observed=assess.xs('active60',level='window')
 assert observed.tests.eq(60).all()
 assert assess.xs('archive65',level='window').tests.eq(65).all()
 assert assess.xs('every6',level='window').tests.eq(60).all()
 for k in ['ever_down','ever_up','never_down_ever_up']:
  assert observed[k].equals(assess.xs('archive65',level='window')[k])
  if k!='never_down_ever_up':assert (observed[k]>=assess.xs('every6',level='window')[k]).all()
