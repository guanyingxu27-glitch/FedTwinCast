"""Delivery stress test. Cap is the cost of 360 FP16 SB rounds.
The strongest test peer is reselected in each paired sample. Test observations
never enter the per-method validation rate locks. No GPU code required.
"""
from paired_accuracy import *
from checkpoint_check import early,read_one,locate
units=['ffa','flex','rot','fedex','fedotab','fedsb']
cases=[(m,b) for b in (4,16,32) for m in units if not(b==32 and m in ['fedex','fedotab'])]
def report(z,x,t,m,b,extra):
 n=len(z['cost'])
 assert n==z['ticks'] and n>0
 assert z['wire'].shape==(n,2) and (np.char.str_len(z['wire'])==64).all()
 if m=='fedex':assert np.array_equal(z['wire'][:,0],z['wire'][:,1])
 assert np.allclose(z['rates'],z['rate']*fractions(n,False),rtol=3.e-14,atol=0.)
 # Derive every fragment from the number of scalars. No operational code is reused.
 dim=1536 if x=='q15' else 2048
 k=SPEC[t][0]
 first=[4*(dim*(k+2)+k+32*(dim+2048)),extra]
 cap=sum(padded(p)for p in first)+padded(32*4*(dim+2048))+360*9*padded(2048)
 if m=='ffa':first.append(32*dim*4)
 if m=='fedsb':first.append(32*(dim+2048)*4)
 assert z['cap']==cap
 def count(d):return 4*d if b==32 else d*2 if b==16 else d//2+(d//64)*2
 A=count(dim*32);B=count(2048*32)
 src={'ffa':B,'fedsb':count(1024)}.get(m,A+B)
 uf=np.full(n+1,src,dtype='i8')
 if m=='fedotab':uf[1::2]=A;uf[2::2]=B
 # The full eight-pair delivery is needed at a FedOTAB stop.
 df=src*(8 if m in ('fedex','fedotab') else 1)
 a=np.zeros((n+1,9),dtype='i8')
 a[0,[0,4]]=(sum(first),sum(map(padded,first)))
 a[:,1]=uf*8;a[:,2]=df;a[:,5]=8*padded(uf);a[:,6]=padded(df)
 if m=='fedotab':
  na=z['choices'].astype(int)
  assert len(na)==n-1 and (na>=0).all() and (na<=24).all()
  a[:n-1,2]=na*A+(24-na)*B
  a[:n-1,6]=na*padded(A)+(24-na)*padded(B)
 else:assert len(z['choices'])==0
 a[:,8]=a[:,4:8].sum(1)
 c=a[:n].cumsum(0);assert np.array_equal(c,z['cost'])
 assert c[-1,8]<=cap<z['over']
 hypothetical=c[-1,8]+a[n,8]
 if m!='fedotab':assert hypothetical==z['over']
 else:
  f=z['over']-hypothetical+padded(df)
  assert any(f==j*padded(A)+(24-j)*padded(B)for j in range(25))
 return cap
def compare(root,out,scripts,mode,models,tasks):
 base=root/'analysis'
 panels=[];allg=[];allh=[];contrasts=[];results=[];proof=[]
 for x,t in itertools.product(models,tasks):
  header=dict(model=x,task=t)
  trx=Trial(base,scripts,x,t)
  folder=base/'narrow_cap'/x/t
  book=js(trx.p)
  initial={};ref={};prefix={};amount=set();actual={};pred={};prices={};schedule={}
  y=None
  def record(label,z,s,dst):
   nonlocal y
   if y is None:y=z['ty']
   assert np.array_equal(y,z['ty'])
   assert str(z['roster'])==initial[s][0] and str(z['readout'])==initial[s][1]
   v=z['test'].reshape(-1,3)[-1]
   lp=z['tce'].reshape(-1,len(y))[-1]
   p=z['tpred'].reshape(-1,len(y))[-1]
   scorecheck(y,p[None],v[None],SPEC[t][0],lp[None])
   actual.setdefault(label,[]).append(v*np.array([100.,100.,1.]))
   pred.setdefault(label,[]).append((p==y).astype('i1'))
   n=len(z['cost']) if z['cost'].ndim>1 else 1
   if 'stop' in z:n=int(z['stop'])
   schedule.setdefault(label,[]).append(n)
   bill=z['cost'].reshape(-1,9)[-1,4:]
   assert bill[:4].sum()==bill[4] and bill[4]<=next(iter(amount))
   prices.setdefault(label,[]).append(bill)
   allh.append(dict(**header,method=label,seed=s,round=n,acc=100*v[0],f1=100*v[1],ce=v[2],init=bill[0],up=bill[1],down=bill[2],ack=bill[3],total=bill[4],sha=digest(dst)))
  for sd in SEEDS:
   first=trx.getfile('val',sd,'right',0)
   assert digest(first)==book['files'][first.name]
   d=readz(first)
   initial[sd]=(str(d['roster']),str(d['readout']),d['vy'],js(trx.meta/(str(sd)+'.json'))['bytes'])
  loaded=0
  for m,b in cases:
   label=m+str(b);u=folder/m/str(b);files={};scores=[];runs=[]
   for r in range(7):
    hit=0
    for sd in SEEDS:
     f=u/'val'/f'{sd}_{r}.npz'
     if mode=='scan' and not f.with_suffix('.json').is_file():continue
     j=js(f.with_suffix('.json'));z=readz(f)
     assert (j['phase'],j['task'],j['seed'],j['bits'],j['k'],j['method'],j['size'])==('val',t,sd,b,r,m,x)
     assert {'transport.py','lowcap.py','LOWCAP.txt','viewtrain.py'}<=set(j['sources'])
     assert all(trx.hashcode(k)==v for k,v in j['sources'].items())
     files[f.name]=digest(f);assert j['sha']==files[f.name]
     assert not set(z).intersection(['test','ty','tce','tpred'])
     assert z['rate']==trx.plan['rates'][m][r] and z['idx']==r and z['bits']==b
     assert str(z['roster'])==initial[sd][0] and str(z['readout'])==initial[sd][1]
     assert np.array_equal(z['vy'],initial[sd][2])
     scorecheck(z['vy'],z['vpred'][None],z['valid'][None],SPEC[t][0])
     if m=='fedsb':
      assert int(z['ticks'])=={4:1296,16:360,32:180}[b]
      if b==16:
       ref=base/'half_sb'/x/t/'val'/f.name
       assert digest(ref)==js(ref.with_suffix('.json'))['sha']
       orig=readz(ref)
       assert orig['ticks'][4]==360
       for key in ['wire','rates','cost']:assert np.array_equal(z[key],orig[key][:360]),(x,t,r,sd,key)
       assert np.array_equal(z['vpred'],orig['vpred'][4])
     amount.add(report(z,x,t,m,b,initial[sd][3]))
     n=len(z['cost']);assert prefix.setdefault((sd,n),str(z['trace']))==str(z['trace'])
     cor=int((z['vpred']==z['vy']).sum());hit+=cor;loaded+=1
     runs.append(dict(**header,method=label,seed=sd,k=r,lr=float(z['rate']),round=n,cap=int(z['cap']),total=z['cost'][-1,8],
       further=int(z['over']),hits=cor,size=len(z['vy']),acc=z['valid'][0]*100,ce=z['valid'][2],sha=files[f.name]))
    scores.append(hit)
   if mode=='scan':continue
   ticket=u/'locked.json';lock=js(ticket)
   sel=int(np.argmax(scores));assert lock['choice']==sel and len(files)==42 and lock['files']==files
   assert lock['correct']==scores and lock['confirm']==digest(trx.p)
   allg.extend([dict(**rr,selected=int(rr['k']==sel)) for rr in runs])
   if mode!='summary':continue
   for sd in SEEDS:
    f=u/'held'/f'{sd}_{sel}.npz';q=js(f.with_suffix('.json'))
    assert q['sha']==digest(f) and q['sources']==lock['sources'] and q['phase']=='held'
    z=readz(f);assert str(z['lock'])==digest(ticket)
    for k,v in readz(u/'val'/f.name).items():assert np.array_equal(z[k],v),k
    record(label,z,sd,f)
  print(x,t,'verified',loaded,'/ 672',flush=True)
  if mode!='scan':assert len(amount)==1 and loaded==672
  if mode!='summary':continue
  # Keep the previous FP16 final-window point as a separate sensitivity check.
  ceiling=next(iter(amount));shape='shaped'
  for sd in SEEDS:
   yy,p,v,b,r,h,ss,_=read_one(root,x,t,sd,'sb16')
   assert np.array_equal(y,yy) and initial[sd][:2]==(r,h)
   assert b[4]==ceiling and np.sum(b[:4])==ceiling
   nam='sb16_window'
   actual.setdefault(nam,[]).append(v);pred.setdefault(nam,[]).append((p==y).astype('i1'))
   schedule.setdefault(nam,[]).append(360);prices.setdefault(nam,[]).append(b)
   allh.append(dict(**header,method=nam,seed=sd,round=360,acc=v[0],f1=v[1],ce=v[2],init=b[0],up=b[1],down=b[2],ack=b[3],total=b[4],sha=ss))
   path=locate(base,x,t,shape,sd);tr=readz(path)
   assert digest(path)==js(path.with_suffix('.json'))['sha']
   assert np.array_equal(y,tr['ty']) and (str(tr['roster']),str(tr['readout']))==initial[sd][:2]
   p,v,b,over=early(tr,ceiling,t)
   actual.setdefault(shape,[]).append(v);pred.setdefault(shape,[]).append((p==y).astype('i1'))
   schedule.setdefault(shape,[]).append(240);prices.setdefault(shape,[]).append(b)
   allh.append(dict(**header,method=shape,seed=sd,round=240,acc=v[0],f1=v[1],ce=v[2],init=b[0],up=b[1],down=b[2],ack=b[3],total=b[4],sha=digest(path)))
  names=list(actual);assert len(names)==18 and names[-1]==shape
  basepair=4*32*((1536 if x=='q15' else 2048)+2048)
  first_wire=8*padded(basepair)+padded(8*basepair)
  init=ceiling-360*9*padded(2048)-padded(basepair)
  assert first_wire+init>ceiling
  for m in ('fedex','fedotab'):
   assert not (folder/m/'32').exists()
   proof.append(dict(**header,method=m+'32',init=init,first=first_wire,cap=ceiling,needed=first_wire+init,deficit=first_wire+init-ceiling))
  arr=np.asarray([actual[m]for m in names]);hit=np.asarray([pred[m]for m in names]);boot=mixed(hit)
  total=np.asarray([prices[m]for m in names])
  assert np.all(total[-1,:,-1]<next(iter(amount))) and arr.shape==(18,6,3)
  means=arr.mean(1)
  for i,m in enumerate(names):
   pp=means[-1]-means[i]
   r=dict(**header,method=m,cap=next(iter(amount)),min_round=min(schedule[m]),max_round=max(schedule[m]))
   for k,field in enumerate(['acc','f1','ce']):
    put(r,field,arr[i,:,k]);put(r,field+'_gap',arr[-1,:,k]-arr[i,:,k])
   r['paired_lo'],r['paired_hi']=np.percentile(boot[-1]-boot[i],[2.5,97.5])
   for k,field in enumerate(['init','up','down','ack','total']):r[field]=total[i,:,k].mean()
   panels.append(r)
  best=means[:-1,0].argmax();fb=means[:-1,1].argmax();lb=means[:-1,2].argmin()
  delta=boot[-1]-boot[:-1].max(0)
  r=dict(**header,variant='shaped',cap=ceiling,charge=int(total[-1,0,4]),ref=names[best],acc=means[-1,0],acc_best=means[best,0],margin=means[-1,0]-means[best,0],
    f1_ref=names[fb],f1=means[-1,1],f1_best=means[fb,1],f1_gap=means[-1,1]-means[fb,1],
    ce_ref=names[lb],ce=means[-1,2],ce_best=means[lb,2],loss_gap=means[-1,2]-means[lb,2])
  r['lower'],r['upper']=np.percentile(delta,[2.5,97.5])
  r['joint_lower'],r['joint_upper']=np.percentile(delta,[2.5/6,100.-2.5/6])
  results.append(r)
  print('budget',x,t,r['ref'],*[round(r[z],4)for z in ['margin','lower','joint_lower','f1_gap','loss_gap']])
 if mode!='scan':emit(out/'narrow_grid.csv',allg)
 if mode=='summary':
  for k,v in [('seeds',allh),('methods',panels),('envelope',results),('infeasible',proof)]:emit(out/('narrow_'+k+'.csv'),v)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('mode',choices=['scan','val','summary'])
 p.add_argument('root',type=Path)
 p.add_argument('--models',nargs='+',choices=MODELS,default=MODELS)
 p.add_argument('--tasks',nargs='+',choices=TASKS,default=TASKS)
 p.add_argument('--scripts',type=Path)
 p.add_argument('--output',type=Path)
 args=p.parse_args()
 assert __debug__ and (args.mode=='scan' or args.output)
 compare(args.root,args.output,args.scripts or args.root/'scripts',args.mode,args.models,args.tasks)
