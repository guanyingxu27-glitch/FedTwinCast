"""Byte-matched comparisons for one FTC configuration over both sets of six seeds.
The wide cap includes 18 transports. For the lower cap, duplicate rates are
scored once and incomplete baseline formats get no score. This is a
follow-up sensitivity check under the same task splits as the main study.
"""
from paired_accuracy import *
from checkpoint_check import early,locate
from fresh_check import COHORT
from carry_rates import rendered
def transport(z,x,t,m,b,extra,tag):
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
 if tag=='wide':cap=sum(padded(p)for p in first)+padded(4224)+360*(8432+8*padded(2560)+1054)-12*23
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

def primary(base,x,t,sd,tag,m,b,k,label):
 q='held'
 if tag=='wide' and b==32:
  root=base/'totalcap'/x/t
  return root/q/f'{m}_{sd}_{k}.npz',root/'choice'/(m+'.json')
 if (tag=='wide' and b==16 and m=='fedsb')or label=='window':
  root=base/'half_sb'/x/t
  return root/q/f'{sd}_{k}.npz',root/'selection.json'
 root=base/('delta_transport'if tag=='wide'else 'narrow_cap')/x/t/m/str(b)
 return root/q/f'{sd}_{k}.npz',root/'locked.json'
def decode(label):
 if label=='window':return 'fedsb',16
 m=label.rstrip('0123456789')
 return m,int(label[len(m):])
def fetch(base,src,x,t,sd,key,k,trx,band,cohort,info,batch):
 m,b=decode(key)
 ticket=src/('carry_'+band+'.json')
 if cohort=='initial':path,lk=primary(base,x,t,sd,band,m,b,k,key)
 else:
  path=base/'seed_delivery'/x/t/band/(key+'_'+str(sd)+'.npz')
  lk=ticket
  if not path.with_suffix('.json').exists():return
 j=js(path.with_suffix('.json'));dg=digest(path)
 assert j['sha']==dg
 z=readz(path)
 assert digest(lk)==str(z['lock'])
 assert (str(z['task']),int(z['seed']))==(t,sd)
 assert str(z['readout'])==info['shared']
 assert z['rate']==trx.plan['rates'][m][k]
 if cohort=='replicate':
  assert (z['entry'],z['band'],z['idx'],z['bits'],z['method'],z['model'])==(key,band,k,b,m,x)
  assert (j['size'],j['seed'],j['task'],j['method'],j['bits'],j['entry'],j['band'],j['k'])==(x,sd,t,m,b,key,band,k)
  assert {'fresh_fit.py','lowcap.py','carry.py','transport.py',ticket.name,'CARRY.txt'}<=j['sources'].keys()
  assert all(digest(src/r)==v for r,v in j['sources'].items())
  prep=base/'fresh_seeds'/x/t
  reg=js(prep/'schedules'/(str(sd)+'.json'))
  assert reg['setup']==digest(prep/'setup'/(str(sd)+'.json'))
  assert reg['roster']==str(z['roster']) and reg['training']==digest(src/'fresh_fit.py')
  assert int(z['cap'])==transport(z,x,t,m,b,info['bytes'],band)
  assert str(z['trace'])==batch.setdefault(int(z['ticks']),str(z['trace']))
  scorecheck(z['vy'],z['vpred'][None],z['valid'][None],SPEC[t][0])
 y=z['ty'];n=len(y)
 tick=int(z['stop']) if 'stop' in z else len(z['cost'])
 test=-1
 if 'test_ticks'in z:
  if key=='window':
   test=int(np.flatnonzero(z['test_ticks']==360)[0]);tick=360
  assert z['test_ticks'][test]==tick
 p=z['tpred'].reshape(-1,n)[test];ce=z['tce'].reshape(-1,n)[test]
 v=z['test'].reshape(-1,3)[test]
 scorecheck(y,p[None],v[None],SPEC[t][0],ce[None])
 bill=z['cost'].reshape(-1,9)[tick-1 if z['cost'].ndim>1 else 0,4:]
 return y,p,v*[100.,100.,1.],bill,tick,float(z['rate']),dg,str(z['roster'])
def compute(root,src,out,bands,cohorts,scan):
 base=root/'analysis';env=[];scores=[];rows=[];peers=[]
 for band in bands:
  ticket=src/('carry_'+band+'.json')
  assert ticket.read_bytes()==rendered(base,band).encode()
  for cohort in cohorts:
   ss=SEEDS if cohort=='initial' else COHORT
   for x,t in itertools.product(MODELS,TASKS):
    trx=Trial(base,src,x,t);key=dict(band=band,cohort=cohort,model=x,task=t)
    book=js(ticket)[x+'_'+t];r=book['rates'];limit=book['cap']
    names=sorted(r)+['shaped']
    k=len(names)-1
    assert k in ([18] if band=='wide' else [16,17])
    ledger={};arr=[];bills=[];turns=[];hit=[];n=0
    for sd in ss:
     plan=js(base/'readout'/x/t/(str(sd)+'_held.json'))
     assert (plan['held'],plan['seed'],plan['task'],plan['size'])==(True,sd,t,x)
     batch={};me=[];hi=[];bi=[];nn=[]
     for alias in names:
      if alias=='shaped':
       if scan:continue
       f=locate(base,x,t,'shaped',sd) if cohort=='initial'else base/'fresh_seeds'/x/t/'replicate'/('shaped_'+str(sd)+'.npz')
       sig=digest(f);assert sig==js(f.with_suffix('.json'))['sha']
       z=readz(f);y=z['ty'];roster=str(z['roster'])
       assert str(z['readout'])==plan['shared']
       lr=.004 if (x,t)==('q30','banking')else .012
       assert np.isclose(z['rates'][0],lr)
       if band=='tight':p,v,b,_=early(z,limit,t);tick=240
       else:
        tick=360;v=z['test'][-1];p=z['tpred'][-1];b=z['cost'][-1,4:]
        scorecheck(y,p[None],v[None],SPEC[t][0],z['tce'].reshape(-1,len(y))[-1:])
        assert b[-1]==limit;v=v*[100.,100.,1.]
      else:
       d=fetch(base,src,x,t,sd,alias,r[alias],trx,band,cohort,plan,batch)
       if d is None:
        assert scan,(x,t,sd,alias)
        continue
       y,p,v,b,tick,lr,sig,roster=d
       n+=1
      assert b[-1]==sum(b[:4]) and b[-1]<=limit and tick>0
      assert ledger.setdefault(sd,roster)==roster
      assert np.array_equal(y,ledger.setdefault('y',y))
      me.append(v);bi.append(b);nn.append(tick);hi.append((p==y).astype('i1'))
      rows.append(dict(**key,method=alias,seed=sd,round=tick,rate=lr,cap=limit,init=b[0],up=b[1],down=b[2],ack=b[3],total=b[4],acc=v[0],f1=v[1],ce=v[2],sha=sig))
     arr.append(me);bills.append(bi);turns.append(nn);hit.append(hi)
    if scan:print(x,t,band,cohort,n,'/',6*k);continue
    assert n==6*k
    arr=np.asarray(arr).transpose(1,0,2);bill=np.asarray(bills).transpose(1,0,2)
    hit=np.asarray(hit).transpose(1,0,2);turns=np.array(turns).T
    assert np.allclose(arr[:,:,0],100*hit.mean(2),rtol=0,atol=1.e-12)
    b=mixed(hit);v=arr.mean(1);cost=bill.mean(1)
    for j,a in enumerate(names):
     q=dict(**key,method=a,min_round=turns[j].min(),max_round=turns[j].max(),cap=limit)
     for u,l in enumerate(['acc','f1','ce']):put(q,l,arr[j,:,u])
     for u,l in enumerate(['init','up','down','ack','total']):q[l]=cost[j,u]
     scores.append(q)
    for a in NAMED+['best']:
     ix=[j for j,z in enumerate(names[:-1])if a=='best'or decode(z)[0]==a]
     assert ix
     j=ix[np.argmax(v[ix,0])];fidx=ix[np.argmax(v[ix,1])];cidx=ix[np.argmin(v[ix,2])]
     gap=b[-1]-b[ix].max(0)
     y=hit[-1]-hit[j]
     q=dict(**key,peer=a,ref=names[j],variant='shaped',acc=v[-1,0],acc_best=v[j,0],margin=v[-1,0]-v[j,0],
       f1_ref=names[fidx],f1=v[-1,1],f1_best=v[fidx,1],f1_gap=v[-1,1]-v[fidx,1],ce_ref=names[cidx],
       ce=v[-1,2],ce_best=v[cidx,2],loss_gap=v[-1,2]-v[cidx,2],cap=limit,total=cost[-1,4],peer_total=cost[j,4],
       gained=int((y>0).sum()),lost=int((y<0).sum()),ahead=int((arr[-1,:,0]>arr[ix,:,0].max(0)).sum()))
     assert np.isclose(q['margin'],100*y.mean())
     for stage,d in [('',1),('joint_',6),('both_',12)]:
      q[stage+'lower'],q[stage+'upper']=np.percentile(gap,[2.5/d,100-2.5/d])
     if a=='best':
      print(band,cohort,x,t,names[j],*[round(q[l],4)for l in ('acc','margin','lower','joint_lower','both_lower','f1_gap','loss_gap')]);env.append(q)
     else:peers.append(q)
 if scan:return
 for tag,z in [('envelope',env),('seeds',rows),('methods',scores),('peers',peers)]:
  emit(out/('delivery_'+tag+'.csv'),z)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('root',type=Path)
 p.add_argument('--scripts',type=Path)
 p.add_argument('--output',type=Path,required=True)
 p.add_argument('--bands',nargs='+',choices=['wide','tight'],default=['wide','tight'])
 p.add_argument('--cohorts',nargs='+',choices=['initial','replicate'],default=['initial','replicate'])
 p.add_argument('--scan',action='store_true')
 a=p.parse_args();assert __debug__
 if not a.scan and (len(set(a.bands))<2 or len(set(a.cohorts))<2):assert 'qc' in a.output.parts
 compute(a.root,a.scripts or a.root/'scripts',a.output,a.bands,a.cohorts,a.scan)
