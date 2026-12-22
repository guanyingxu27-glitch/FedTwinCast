"""Audit the 360-round shared-readout experiments directly from .npz traces.
Uses Python and NumPy only. The 'check' command never reads a held-out file.
Do not disable assertions. All displayed accuracy and macro-F1 values are %.
"""
from pathlib import Path
import numpy as np
import hashlib,csv,json,math,itertools,argparse,os
MODELS=['q15','q30']
TASKS=['massive','clinc','banking']
METHODS=['avg','ffa','flex','rot','fedex','fedotab','fedsb','right','fedtwincast']
SEEDS=list(range(62001,62007))
def js(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def bytesum(q):return hashlib.sha256(q).hexdigest()
def emit(path,rows):
 path.parent.mkdir(exist_ok=True,parents=True)
 assert rows
 with path.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]))
  w.writeheader()
  for r in rows:
   assert set(r)==set(rows[0]),(r,rows[0])
   w.writerow(r)
 print(path.name,len(rows))

seeds=np.random.default_rng(1903624).integers(0,len(SEEDS),(5000,len(SEEDS)))
def ci(v):
 a=np.asarray(v,dtype=float)
 assert a.shape[0]==6 and np.isfinite(a).all()
 lo,hi=np.percentile(a[seeds].mean(1),[2.5,97.5],axis=0)
 return a.mean(0),lo,hi
def put(d,k,raw):
 m,l,h=ci(raw)
 d[k]=float(m);d[k+'_lo']=float(l);d[k+'_hi']=float(h)
def stability(ck,val,task):
 # No test metrics as inputs. Three complete consecutive 30-round windows, 6-round cadence.
 # A 0.20-pp boundary is inclusive. Resolve it on whole prediction counts, never by
 # subtracting two nearly equal floating-point fractions or adding an epsilon.
 num=SPEC[task][2]
 hits=np.rint(num*val[:,:,0]).astype(np.int64)
 assert np.allclose(val[:,:,0],hits/num,rtol=0,atol=8.e-16)
 vt=np.mean(val,0)
 assert vt.shape==(len(ck),3) and len(val)==6 and np.isfinite(vt).all()
 rec=[]
 for j,r in enumerate(ck):
  if r<120 or r%6:continue
  times=ck[j-14:j+1]
  assert np.array_equal(times,np.arange(r-84,r+1,6))
  win=vt[j-14:j+1].reshape(3,5,3).mean(1)
  totals=hits[:,j-14:j+1].sum(0).reshape(3,5).sum(1)
  gap=int(np.ptp(totals));den=num*len(val)*5
  a=100*gap/den;assert abs(a-100*np.ptp(win[:,0]))<2.e-12
  c=np.ptp(win[:,2])/win[:,2].mean()*100.
  good=gap*500<=den
  assert good==(a<=.2)
  rec.append(dict(round=int(r),acc_range_pp=a,ce_range_pct=c,valid_acc=100*vt[j,0],valid_ce=vt[j,2],passes=int(good and c<=2.0)))
 entry=None
 for row in rec[::-1]:
  if not row['passes']:break
  entry=row['round']
 return rec,entry
def tickset(n):
 return np.array([0,1,3,6,9,12,15,18,21,24]+list(range(30,n+1,6)))

def fractions(n,fixed):
 if fixed:return np.ones(n)
 t=np.clip((np.arange(1,n+1)-24)/216,0,1)
 return .02+.49*(1+np.cos(t*np.pi))
SPEC={'massive':(60,5932,1972,2883),'clinc':(150,9000,3000,4500),'banking':(77,5003,1000,3080)}
def scores(y,q,classes):
 assert np.max(q)<classes and np.min(q)>=0 and y.ndim==1 and q.shape[-1]==len(y)
 lead=q.shape[:-1];n=int(np.prod(lead));z=q.reshape(n,-1);ok=z==y
 a=z+np.arange(n,dtype='i4')[:,None]*classes
 pos=np.bincount(a.ravel(),minlength=n*classes).reshape(n,classes)
 good=np.bincount(a[ok],minlength=n*classes).reshape(n,classes)
 cnt=np.bincount(y,minlength=classes)
 f1=(2*good[:,cnt>0]/(cnt+pos)[:,cnt>0]).mean(1)
 return ok.mean(1).reshape(lead),f1.reshape(lead)
def scorecheck(y,pred,metrics,k,ce=None):
 acc,f1=scores(y,pred,k)
 assert np.isfinite(metrics).all() and (metrics[...,2]>=0).all()
 assert np.array_equal(acc,metrics[...,0])
 assert np.max(abs(f1-metrics[...,1]))<2.e-12,(f1,metrics[...,1])
 if ce is not None:
  assert np.isfinite(ce).all() and np.min(ce)>=0 and ce.shape==pred.shape
  assert np.allclose(ce.astype('f8').mean(-1),metrics[...,2],rtol=1.e-7,atol=1.e-8)
# Independent bytes check: byte counts of all payloads, per-message headers and total.
def padded(x):return x+56*((x+1343)//1344)
def costcheck(q,size,t,m,n):
 width={'q15':1536,'q30':2048}[size];k=SPEC[t][0]
 A=width*128;B=2048*128;AB=A+B;R=32*32*4
 hdr=(width*(k+2)+k)*4+AB
 M={'ffa':A,'fedsb':AB,'fedtwincast':8*528}.get(m,0)
 base={'right':B,'fedtwincast':B,'ffa':B,'fedsb':R}.get(m,AB)
 up=np.full(n,base,dtype='i8');fa=np.zeros(n,dtype='i8')
 if m=='fedotab':
  up[1::2]=A;up[2::2]=B
 if m=='fedtwincast':
  fa[:12]=1031;fa[12:]=1054
 u=np.zeros((n,9),dtype='i8')
 u[0,0]=hdr+M;u[0,4]=padded(hdr)+padded(M)
 u[:,1]=8*up;u[:,5]=8*padded(up);u[:,3]=u[:,7]=fa
 if m=='fedtwincast':u[:,2]=u[:,6]=8432
 else:
  bn=base*(8 if m in ['fedotab','fedex'] else 1)
  u[:,2]=bn;u[:,6]=padded(bn)
 u[:,8]=u[:,4:8].sum(1)
 assert np.array_equal(u,q['final']),(q['final'][0],u[0])
 v=u.copy()
 if m=='fedotab':
  na,nb=q['fits'][:,:2].astype('i8').T
  assert (na+nb==24).all()
  v[:-1,2]=na*A+nb*B;v[:-1,6]=na*padded(A)+nb*padded(B)
  v[:,8]=v[:,4:8].sum(1)
 assert np.array_equal(v,q['cont'])
 z=u.copy();z[1:]+=np.cumsum(v[:-1],0)
 assert np.array_equal(z,q['cost']) and (np.diff(z[:,8])>0).all()
 assert np.array_equal(z[:,8],z[:,4:8].sum(1))

def readz(p,fields=None):
 with np.load(p,allow_pickle=False) as f:return {k:f[k] for k in (fields if fields else f.files)}

class Trial:
 def __init__(self,analysis,scripts,x,t):
  self.a=analysis;self.s=scripts;self.x=x;self.t=t
  self.r=analysis/'paired'/x/t;self.plan=js(scripts/'readout.json')
  self.meta=analysis/'readout'/x/t;self.p=analysis/'triallock'/x/(t+'.json')
  self.hash={};self.ids={};self.comm={};self.truth={}
  assert set(self.plan['rates'])==set(METHODS)
  self.width={'q15':1536,'q30':2048}[x];self.labels=SPEC[t][0]
  self.selection=None
 def hashcode(self,name):
  assert name and Path(name).name==name and name not in ('.','..')
  if name not in self.hash:self.hash[name]=digest(self.s/name)
  return self.hash[name]
 def getfile(self,kind,seed,m,k):
  return self.r/kind/f'{m}_{seed}_{k}.npz'
 def accounting(self,z,m,extra,n=360):
  # Undo the separately fragmented, one-off readout message, then
  # re-derive every header, feedback, unicast and uplink byte.
  short={}
  for field in ('cont','final','cost'):
   v=z[field].copy()
   assert v.shape==(n,9) and np.all(v>=0) and np.array_equal(v[:,4:8].sum(1),v[:,8])
   v[:n if field=='cost' else 1,[0,4,8]]-=np.array([extra,padded(extra),padded(extra)])
   short[field]=v
  if m=='fedotab':short['fits']=z['fits']
  costcheck(short,self.x,self.t,m,n)
 def readout(self,seed,held):
  h=js(self.meta/(str(seed)+'.json'))
  k,train,dev,test=SPEC[self.t]
  count={'banking':4000,'clinc':6000,'massive':5490}[self.t]
  assert h['counts']==[count,train,dev] and h['role']==[0,1,2] and not h['held']
  assert h['seed']==seed and h['task']==self.t and h['size']==self.x
  assert h['source']==self.hashcode('mview.py')
  d=self.width
  n=4*(3*(d*(k+2)+1)+33*k)
  assert h['bytes']==n==4*sum(math.prod(v) for v in h['objects'].values())
  if held:
   w=js(self.meta/(str(seed)+'_held.json'))
   assert w['held'] and w['role']==[0,3] and w['counts']==[count,test]
   assert all(w[q]==h[q] for q in ('source','task','seed','size','source_sha','objects','shared','bytes'))
   assert w['lock']==digest(self.p)
  return h
 def file(self,kind,seed,m,k):
  f=self.getfile(kind,seed,m,k)
  d=js(f.with_suffix('.json'))
  assert digest(f)==d['sha'] and d['rounds']==360
  assert (d['size'],d['task'],d['seed'],d['method'],d['idx'],d['phase'])==(self.x,self.t,seed,m,k,kind)
  codes=d['codes']
  assert {'viewtrain.py','mview.py','viewmodel.py','readout.json','iv.py','train.py','protocol.json','devprobe.py'}<=set(codes)
  assert all(v==self.hashcode(key) for key,v in codes.items()),f
  z=readz(f)
  held=kind=='held'
  if not held:assert not {'test','tpred','ty','tce','train'}.intersection(z) and d['confirm'] is None
  for key in ('size','task','seed','method','idx','roster'):
   assert d[key]==z[key].item()
  assert z['mode']==kind and z['initmax']<.0006 and z['dcheck'].shape==(4,) and np.max(z['dcheck'])<.001
  assert z['roster']==self.ids.setdefault(seed,d['roster'])
  assert len(z['server'])==360 and z['server'].dtype.kind=='U'
  b=self.readout(seed,held)
  assert z['readout']==b['shared']
  lr=self.plan['smoke' if kind=='check' else 'rates'][m][k]
  assert lr==d['rate']==z['lr0']
  np.testing.assert_allclose(z['rates'],lr*fractions(360,False),rtol=3.e-14,atol=0)
  ck=tickset(360) if held else tickset(360)[-5:]
  assert np.array_equal(z['ticks'],ck)
  self.accounting(z,m,b['bytes'])
  if m=='fedtwincast':
   assert z['sensitivity'].shape==(8,) and np.all(z['sensitivity']>0)
   assert abs(z['sensitivity'].sum()-8)<1.e-12 and z['wire'].shape==(360,)
   assert np.all(z['effects'][:,2]==0)
  assert len(z['vy'])==SPEC[self.t][2]
  assert np.array_equal(z['vy'],self.truth.setdefault('val',z['vy']))
  assert z['valid'].shape==(len(ck),3)
  scorecheck(z['vy'],z['vpred'],z['valid'],self.labels)
  if held:
   assert self.selection and self.selection[m]==k and d['confirm']==digest(self.p)
   assert z['test'].shape==z['train'].shape==z['valid'].shape
   assert np.isfinite(z['train']).all() and len(z['ty'])==SPEC[self.t][3]
   assert np.array_equal(z['ty'],self.truth.setdefault('test',z['ty']))
   scorecheck(z['ty'],z['tpred'],z['test'],self.labels)
   scorecheck(z['ty'],z['tpred'][-1],z['test'][-1],self.labels,z['tce'])
   old=readz(self.getfile('val',seed,m,k))
   for key in old:
    if key=='mode':continue
    sub=z[key][-5:] if key in ('ticks','valid','vpred') else z[key]
    assert np.array_equal(old[key],sub),(f,key)
   assert z['owner'].shape==(64,) and z['active'].shape==(360,8) and z['batches'].shape==(360,2,8,8)
   assert np.all(np.sort(z['active'].reshape(-1,24))==np.arange(24))
   a=z['owner'].tobytes()+z['active'].tobytes()+z['batches'].astype('i8').tobytes()
   assert bytesum(a)==d['roster'],(str(f),z['owner'].dtype,z['active'].dtype)
  return z,d
 def grid(self):
  ans={};hits={};rows=[];trace=[]
  for m in METHODS:
   choices=[]
   for k,lr in enumerate(self.plan['rates'][m]):
    vals=[]
    for seed in SEEDS:
     z,u=self.file('val',seed,m,k)
     hits[self.getfile('val',seed,m,k).name]=u['sha']
     vals.append(z['valid'].mean(0))
     trace.append(dict(model=self.x,task=self.t,method=m,seed=seed,k=k,lr=lr,val_pct=100*vals[-1][0],
      val_f1=100*vals[-1][1],val_ce=vals[-1][2],init_plus_headers=int(z['cost'][0,4]),total_bytes=int(z['cost'][-1,8]),
      seconds=u['seconds'],peak=u['peak'],sha=u['sha']))
    choices.append(np.mean(vals,0))
   assert len(choices)==7
   ix=int(np.argmax(np.array(choices)[:,0]))
   ans[m]=ix
   for i,v in enumerate(choices):
    rows.append(dict(model=self.x,task=self.t,method=m,k=i,lr=self.plan['rates'][m][i],selected=int(ix==i),acc=100*v[0],f1=100*v[1],ce=v[2]))
  assert len(hits)==378
  if self.p.exists():
   spec=js(self.p)
   assert spec['files']==hits and spec['choice']==ans and spec['codes']==u['codes']
   assert spec['scope']=='held' and spec['size']==self.x and spec['task']==self.t
   np.testing.assert_allclose([spec['scores'][r['method']][r['k']] for r in rows],[[r['acc']/100,r['f1']/100,r['ce']] for r in rows],rtol=1.e-14)
   self.selection=ans
  return rows,trace
 def summary(self):
  assert self.selection
  end=[];seeds_out=[];curve=[];limits=[];progress=[];pairs=[];target=[]
  data={};initial={}
  ck=tickset(360)
  for m in METHODS:
   chosen=self.selection[m];sample=[]
   prefix=dict(model=self.x,task=self.t,method=m,k=chosen,lr=self.plan['rates'][m][chosen])
   for seed in SEEDS:
    z,d=self.file('held',seed,m,chosen)
    # Empty adapted residuals have the same effective matrix, even when
    # two multiplications differ by floating-point roundoff.
    for key in ('train','test','valid'):
     assert np.allclose(initial.setdefault((key,seed),z[key][0]),z[key][0],atol=5.e-6,rtol=0)
    sample.append({r:z[r] for r in ['valid','test','train','cost']})
    seeds_out.append(dict(**prefix,seed=seed,valid=100*z['valid'][-1,0],test=100*z['test'][-1,0],
        f1=100*z['test'][-1,1],ce=z['test'][-1,2],loss=z['train'][-1,2],init=z['cost'][-1,4],up=z['cost'][-1,5],
        down=z['cost'][-1,6],feedback=z['cost'][-1,7],total=z['cost'][-1,8],roster=d['roster'],peak=d['peak'],sha=d['sha']))
   val,te,tr,cost=[np.stack([z[k] for z in sample]) for k in ['valid','test','train','cost']]
   windows,entry=stability(ck,val,self.t)
   limits.extend({**prefix,**w} for w in windows)
   data[m]=(prefix,val,te,tr,cost)
   row=dict(**prefix,first_sustained=entry or '',stable=int(bool(entry)),first_pass=next((z['round'] for z in windows if z['passes']),''),n=6)
   for name,col in [('init',4),('up',5),('down',6),('feedback',7),('total',8)]:
    put(row,name,cost[:,-1,col])
   for name,col in [('test_acc',te[:,:,0]*100),('test_f1',te[:,:,1]*100),('test_ce',te[:,:,2]),('val_acc',val[:,:,0]*100),
          ('val_ce',val[:,:,2]),('train_acc',tr[:,:,0]*100),('train_ce',tr[:,:,2])]:
    put(row,name,col[:,-1])
   end.append(row)
   for i,r in enumerate(ck):
    point=dict(**prefix,round=int(r))
    for name,a in [('test',te),('val',val),('train',tr)]:
     put(point,name+'_acc',a[:,i,0]*100.)
     put(point,name+'_f1',a[:,i,1]*100.)
     put(point,name+'_ce',a[:,i,2])
    for name,j in [('init',4),('up',5),('down',6),('feedback',7),('total',8)]:
     point[name]=float(cost[:,r-1,j].mean()) if r>0 else float(cost[:,0,4].mean()) if j in (4,8) else 0.
    curve.append(point)
  # Descriptive contrasts at every common measured endpoint, no interpolation.
  # Paired intervals condition on the selected setting, task and seed panel.
  denom=SPEC[self.t][2]*len(SEEDS)*5
  period=np.arange(6,361,6)
  at=ck.searchsorted(period)
  def counts(v):
   return np.rint(v[:,:,0]*SPEC[self.t][2]).astype('i8').sum(0)
  start=int(counts(data['right'][1])[0])*5
  full=int(counts(data['right'][1])[-5:].sum())
  for m,(prefix,v,te,tr,cost) in data.items():
   acc=counts(v)
   assert acc[0]*5==start
   num=np.convolve(acc[at],np.ones(5,dtype='i8'),'valid')
   for q in [50,75,90,95,100]:
    if full<=start:
     target.append(dict(**prefix,level=q,threshold='',first='',sustained='',at360=0,baseline_gain=100*(full-start)/denom))
     continue
    ok=(num-start)*100>=(full-start)*q
    match=period[4:][ok]
    rev=np.minimum.accumulate(ok[::-1])[::-1]
    target.append(dict(**prefix,level=q,threshold=100*(start+(full-start)*q/100)/denom,first=int(match[0]) if len(match) else '',
      sustained=int(period[4:][rev][0]) if np.any(rev) else '',at360=int(ok[-1]),baseline_gain=100*(full-start)/denom))
   if m=='fedtwincast':continue
   _,vft,tft,rft,cft=data['fedtwincast']
   for i,round_id in enumerate(ck):
    row=dict(**prefix,round=int(round_id))
    for key,dx in [('acc',100*(tft[:,i,0]-te[:,i,0])),('f1',100*(tft[:,i,1]-te[:,i,1])),('ce',tft[:,i,2]-te[:,i,2]),('train_ce',rft[:,i,2]-tr[:,i,2]),('val_acc',100*(vft[:,i,0]-v[:,i,0]))]:
     put(row,key,dx)
    progress.append(row)
   for key,a in [('test_acc',100*(tft[:,-1,0]-te[:,-1,0])),('test_f1',100*(tft[:,-1,1]-te[:,-1,1])),
       ('test_ce',tft[:,-1,2]-te[:,-1,2]),('val_acc',100*(vft[:,-1,0]-v[:,-1,0])),('train_ce',rft[:,-1,2]-tr[:,-1,2]),
       ('down',cft[:,-1,6]-cost[:,-1,6]),('total',cft[:,-1,8]-cost[:,-1,8])]:
    r=dict(**prefix,metric=key,positive=int(sum(a>0)),ties=int(sum(a==0)),negative=int(sum(a<0)))
    put(r,'difference',a)
    pairs.append(r)
  return end,seeds_out,curve,limits,pairs,target,progress
def main():
 p=argparse.ArgumentParser()
 p.add_argument('phase',choices=['check','scan','grid','summary'])
 p.add_argument('analysis',type=Path,help='Path to the conv360/analysis folder')
 p.add_argument('--models',nargs='+',choices=MODELS,default=MODELS)
 p.add_argument('--tasks',nargs='+',choices=TASKS,default=TASKS)
 p.add_argument('--scripts',type=Path,help='Matching, staged code in conv360/scripts')
 p.add_argument('--output',type=Path)
 a=p.parse_args()
 s=a.scripts or a.analysis.resolve().parent/'scripts'
 if not __debug__:raise SystemExit("Do not use Python -O")
 agg={}
 for x,t in itertools.product(a.models,a.tasks):
  g=Trial(a.analysis,s,x,t)
  if a.phase in ('check','scan'):
   kind='check' if a.phase=='check' else 'val'
   cases=sorted((g.r/kind).glob('*.json'))
   c=0
   for f in cases:
    d=js(f)
    z,u=g.file(kind,d['seed'],d['method'],d['idx'])
    c+=len(z['vpred'])*len(z['vy'])
   print('Verified',x,t,kind,len(cases),'trajectories',c,'validation predictions',flush=True)
   continue
  rows,trace=g.grid()
  for key,df in [('grid',rows),('scan',trace)]:agg.setdefault(key,[]).extend(df)
  if a.phase=='summary':
   for key,df in zip(['scores','seeds','curves','stability','pairs','targets','differences'],g.summary()):agg.setdefault(key,[]).extend(df)
  print('Verified',x,t,g.selection,flush=True)
 if agg:
  assert a.output,'Please specify --output'
  a.output.mkdir(exist_ok=True,parents=True)
  for k,df in agg.items():emit(a.output/('shared_'+k+'.csv'),df)
if __name__=='__main__':main()
