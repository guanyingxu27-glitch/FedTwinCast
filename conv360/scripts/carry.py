"""Frozen-rate repeat of the 18 transport variants under two cost ceilings.
Reuses lowcap.Channel, lowcap.account and the exact learner update block in lowcap.
The only research inputs changed from the first comparison are the training seeds.
"""
from fresh_fit import Replication,SEEDSET
from viewtrain import *
import argparse,fcntl
import transport as wire,lowcap as endpoint
from lowcap import Channel,account
def ticket(tag):return S/('carry_'+tag+'.json')
def sources(tag):
 return {**book(),**{k:sha(S/k)for k in ('fresh_fit.py','fresh.py','lowcap.py','transport.py',
  'carry.py','CARRY.txt','FRESH.txt','shapeopt.py','rankpush.py','uplink.py',ticket(tag).name)}}
def rerun(job,tag,key,k,dst,lock):
 init0=time.perf_counter();seed=job.seed
 assert job.test and seed in SEEDSET and k==lock['rates'][key]
 if key=='window':m,b='fedsb',16
 else:m,b=key.rstrip('0123456789'),int(key[len(key.rstrip('0123456789')):])
 assert m in endpoint.CFG and b in (4,16,32) and (tag=='wide'or endpoint.feasible(m,b))
 d=job.d;view=job.view;_,A,B,head,(owner,active,samples)=job.config
 init=[sizebase(head),view.cost];cap=(wire.cap_for(head,view) if tag=='wide' else endpoint.cap_for(head,view))
 assert cap==lock['cap']
 a=A;b0=B;pin=None
 if m=='ffa':
  a=gpu32(np.random.default_rng(202601+seed).uniform(-len(A)**-.5,len(A)**-.5,size=(len(A),32)))
  b0=torch.zeros_like(B);pin=(A,B);init.append(SZ_A)
 elif m=='fedex':residual=torch.zeros(len(A),2048,device='cuda')
 elif m=='fedotab':la=A.repeat(24,1,1);lb=B.repeat(24,1,1)
 elif m=='fedsb':
  if job.sub is None:job.sub=view.subspace(A,B,head)
  a,b0,_=job.sub;pin=(A,B);init.append(SZ_AB)
  middle=torch.zeros((32,32),device='cuda')
  n=(cap-account(m,b,1,init)[4])//account(m,b,2,init)[8]
  assert n==({4:1296,16:360,32:180} if tag=='tight' else (
    {4:1969,16:547,32:273}if SZ=='q15'else {4:1957,16:543,32:271}))[b],(n,cap)
  if n>360:
   if not hasattr(job,'longer') or len(job.longer[1])<n:
    full=prep_long(d,seed,3*((n+2)//3))[-1]
    assert np.array_equal(owner,full[0]) and np.array_equal(active,full[1][:360]) and np.array_equal(samples,full[2][:360])
    job.longer=full
   active,samples=job.longer[1][:n],job.longer[2][:n]
  else:active,samples=active[:n],samples[:n]
 records=[];prices=[];rates=[];switches=[]
 spent=np.zeros(9,dtype='i8')
 rate=PARS['rates'][m][k]
 for t,(ix,ids)in enumerate(zip(active,samples),1):
  final=np.array(account(m,b,t,init),'i8')
  assert spent[8]+final[8]<=cap
  tx=Channel(b,m);rx=Channel(b,m)
  lr=rate*sched(t,'decay');rates.append(lr)
  unit=None
  if m in ('ffa','flex','rot','fedex'):
   base=(residual,)if m=='fedex' else pin
   ai,bi=view.adam(d,head,ids,a.repeat(8,1,1),b0.repeat(8,1,1),lr,flags=(int(m!='ffa'),1),base=base)
   if m!='ffa':ai=tx.send(ai,a)
   else:assert torch.equal(ai,a.expand_as(ai))
   bi=tx.send(bi,b0)
   if m=='fedex':
    # Reuse the exact upload messages. All receivers hold the preceding pair.
    a=ai.mean(0);b0=bi.mean(0)
    residual=residual+((ai@bi).mean(0)-a@b0)
    state=(a,b0,(residual,))
    rx=tx
   else:
    if m=='rot':ai,bi,_=procrustes(ai,bi,a,b0,t)
    if m=='flex':
     alg._svd_id=f'{seed}_{k}_{t}'
     af,bf,_=flex_retract(ai,bi)
    else:af=ai.mean(0);bf=bi.mean(0)
    if m!='ffa':a=rx.send(af,a)
    b0=rx.send(bf,b0)
    state=(a,b0,pin)
  elif m=='fedsb':
   upd=view.adam(d,head,ids,a.repeat(8,1,1),b0.repeat(8,1,1),lr,base=pin,R=middle)
   updates=tx.send(upd,middle)
   middle=rx.send(updates.mean(0),middle)
   state=(a,middle@b0,pin)
  else:
   assert m=='fedotab'
   flags=(1,1)if t==1 else ((1,0)if t%2==0 else (0,1))
   ai,bi=view.adam(d,head,ids,la[ix],lb[ix],lr*(10 if flags==(1,0) else 1),flags)
   if flags[0]:la[ix]=tx.send(ai,la[ix])
   else:assert torch.equal(ai,la[ix])
   if flags[1]:lb[ix]=tx.send(bi,lb[ix])
   else:assert torch.equal(bi,lb[ix])
   ai=la[ix];bi=lb[ix];G=(ai@bi).mean(0)
   aa,bb,count,_=individual_otab(la,lb,G)
   trial=np.array(account(m,b,t,init,count),'i8')
   over=int(spent[8]+trial[8]+account(m,b,t+1,init)[8])
   if over<=cap:
    unit=trial
    # Either factor may coincide exactly. Determine which was chosen by
    # recomputing both projections for the small tie case.
    upd_a=(aa!=la).any(dim=(1,2))
    upd_b=(bb!=lb).any(dim=(1,2))
    assert not (upd_a&upd_b).any()
    if int(upd_a.sum())!=count:
     same=torch.nonzero(~(upd_a|upd_b)).flatten()
     assert len(same)>=count-int(upd_a.sum())>=0
     upd_a[same[:count-int(upd_a.sum())]]=True
    assert int(upd_a.sum())==count
    if count:la[upd_a]=rx.send(aa[upd_a],la[upd_a])
    if count<24:lb[~upd_a]=rx.send(bb[~upd_a],lb[~upd_a])
    switches.append(count)
   else:
    af=rx.send(ai,A);bf=rx.send(bi,B)
    state=(A,torch.zeros_like(B),((af@bf).mean(0),))
  if m!='fedotab':over=int(spent[8]+final[8]+account(m,b,t+1,init)[8])
  size=final if unit is None else unit
  assert (tx.used,rx.used)==(size[1],size[2]),(m,t,tx.used,rx.used,size)
  spent+=size;prices.append(spent.copy())
  records.append((tx.h.hexdigest(),rx.h.hexdigest()))
  if over>cap:break
 assert spent[8]<=cap<over
 n=len(prices)
 assert n==len(records)
 if m=='fedsb':assert n==len(active)
 v,p,_=job.valid.evaluate(view,state[0],state[1],head,state[2])
 out=dict(method=m,bits=b,idx=k,rate=rate,task=TASK,model=SZ,seed=seed,valid=v,vpred=p.astype('u1'),vy=job.valid.y.astype('u1'),
          cost=prices,cap=cap,over=over,ticks=n,wire=records,roster=job.roster,rates=rates,readout=view.fitref,
          trace=hashfields(owner,active[:n],samples[:n]),choices=switches)
 score,p,ce=job.hset.evaluate(view,state[0],state[1],head,state[2])
 out.update(test=score,tpred=p.astype('u1'),tce=ce,ty=job.hset.y.astype('u1'),lock=sha(ticket(tag)),band=tag,entry=key)
 tmp=dst.with_suffix('.stage')
 with tmp.open('wb') as f:np.savez_compressed(f,**out)
 tmp.replace(dst);elapsed=time.perf_counter()-init0
 stamp(dst.with_suffix('.json'),dict(size=SZ,task=TASK,seed=seed,method=m,bits=b,k=k,entry=key,band=tag,
    sources=sources(tag),seconds=elapsed,peak=torch.cuda.max_memory_reserved(),sha=sha(dst)))
 print('CARRY',SZ,TASK,tag,key,seed,k,n,cap,int(spent[8]),round(elapsed,3),flush=True)
def main():
 p=argparse.ArgumentParser()
 p.add_argument('tag',choices=['wide','tight'])
 p.add_argument('--seeds',type=int,nargs='+',choices=SEEDSET,default=SEEDSET)
 p.add_argument('--keys',nargs='+')
 a=p.parse_args()
 tag=a.tag
 lock=json.loads(ticket(tag).read_text())[SZ+'_'+TASK]
 assert len(lock['rates']) in ([18] if tag=='wide' else [16,17])
 keys=a.keys or sorted(lock['rates'],key=lambda s:0 if s=='fedsb4'else 1)
 root=DIR/'seed_delivery'/SZ/TASK/tag
 root.mkdir(exist_ok=True,parents=True)
 d=None
 for seed in a.seeds:
  u=None
  for key in keys:
   k=lock['rates'][key]
   f=root/(key+'_'+str(seed)+'.npz')
   with f.with_suffix('.lock').open('a')as fd:
    try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:continue
    meta=f.with_suffix('.json')
    if meta.is_file():
     z=json.loads(meta.read_text())
     assert z['sha']==sha(f) and z['sources']==sources(tag) and (z['entry'],z['k'],z['seed'])==(key,k,seed)
     continue
    if d is None:d=Last(.138)
    if u is None:u=Replication(d,seed)
    rerun(u,tag,key,k,f,lock)
  del u
 print('END_CARRY',SZ,TASK,tag,flush=True)
if __name__=='__main__':main()