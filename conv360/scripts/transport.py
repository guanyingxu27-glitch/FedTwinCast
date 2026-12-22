"""Extra competitor-side compression for the capped benchmark.
Implementation variant only. The full-precision controls remain available.
"""
from viewtrain import *
import argparse,fcntl
ROOT=DIR/'delta_transport'/SZ/TASK
CFG=['ffa','flex','rot','fedex','fedotab','fedsb']
FORM=[(m,p)for p in (4,16)for m in CFG if p==4 or m!='fedsb']
def signature():return {**book(),'transport.py':sha(Path(__file__)),'TRANSPORT.txt':sha(S/'TRANSPORT.txt')}
def loc(mode,m,b,sd,k):
 return ROOT/m/str(b)/mode/f'{sd}_{k}.npz'
def seal(m,b):return ROOT/m/str(b)/'locked.json'
def done0(f):
 j=f.with_suffix('.json')
 if not j.exists():return False
 z=json.loads(j.read_text())
 assert z['sha']==sha(f) and z['sources']==signature()
 return True
def commit(m,b):
 pts=[];files={};caps=set();lens=[]
 for k in range(7):
  n=0;ns=[]
  for sd in SEEDS:
   p=loc('val',m,b,sd,k);assert done0(p),p
   r=loadz(p);assert not {'test','tpred','ty','tce'}.intersection(r)
   assert r['seed']==sd and r['rate']==PARS['rates'][m][k]
   assert r['cost'][-1,8]<=r['cap']<r['over']
   assert r['valid'][0]==np.mean(r['vy']==r['vpred'])
   n+=int((r['vy']==r['vpred']).sum());files[p.name]=sha(p)
   caps.add(int(r['cap']));ns.append(len(r['cost']))
  pts.append(n);lens.append(ns)
 assert len(caps)==1 and len(files)==42
 desc=dict(method=m,size=SZ,task=TASK,bits=b,files=files,correct=pts,steps=lens,
   sources=signature(),choice=int(np.argmax(pts)),cap=caps.pop(),confirm=sha(sealed()))
 f=seal(m,b)
 if f.exists():assert json.loads(f.read_text())==desc
 else:stamp(f,desc)
 print('LOCK',SZ,TASK,m,b,desc['choice'],min(sum(lens,[])),max(sum(lens,[])),flush=True)
 return desc
def width(bytes32,bits):
 assert bytes32%256==0 and bits in (16,4)
 return bytes32//2 if bits==16 else (bytes32//256)*34
class Link:
 def __init__(self,bits):
  self.b=bits
  self.h=hashlib.sha256()
  self.used=0
 def send(self,z,prev):
  # Decode only from the transmitted byte buffer and a common reference.
  w=(z-prev).contiguous()
  if self.b==16:
   raw=take(w.half()).astype('<f2',copy=False).tobytes()
   delta=np.frombuffer(raw,dtype='<f2').astype('f4')
  else:
   u=w.reshape(-1,64)
   maximum=u.abs().amax(dim=1,keepdim=True).half().contiguous()
   sc=maximum.float()
   val=torch.round(u*(7./sc.clamp_min(2.**-24))).clamp(-7.,7.).to(torch.int16)+7
   pack=(val[:,::2]+(val[:,1::2]<<4)).to(torch.uint8)
   raw=take(torch.cat([maximum.view(torch.uint8),pack],1)).tobytes()
   blocks=np.frombuffer(raw,dtype='u1').reshape(-1,34)
   mag=blocks[:,:2].copy().view('<f2').astype('f4')
   q=np.empty((len(blocks),64),'i1')
   q[:,::2]=blocks[:,2:]&15;q[:,1::2]=blocks[:,2:]>>4
   assert q.max()<15
   delta=(q.astype('f4')-7)*(mag/np.float32(7))
  assert np.isfinite(delta).all() and len(raw)==width(4*z.numel(),self.b)
  self.h.update(raw);self.used+=len(raw)
  return prev+gpu32(delta.reshape(tuple(z.shape)))
def account(m,b,t,init,count=None):
 u=width(SZ_A,b);v=width(SZ_B,b)
 pair=u+v;per=pair;out=pair
 if m=='ffa':per=out=v
 if m=='fedsb':per=out=width(SZ_R,b)
 if m in ('fedex','fedotab'):
  out=8*pair
  if m=='fedotab':per=pair if t==1 else (u if t%2==0 else v)
 links=([u]*count+[v]*(24-count))if count is not None else [out]
 return comm(init if t==1 else [],[per]*8,links)
def cap_for(head,view):
 return comm([sizebase(head),view.cost,8*528],[],[])[4]+360*(8432+8*2672)+12*1031+348*1054
def run_one(job,m,b,k):
 init0=time.perf_counter();seed=job.seed;held=job.test
 phase='held' if held else 'val'
 dst=loc(phase,m,b,seed,k)
 if done0(dst):return
 if held:
  ticket=json.loads(seal(m,b).read_text())
  assert ticket['choice']==k and ticket['sources']==signature()
 else:assert not job.view.held
 d=job.d;view=job.view;_,A,B,head,(owner,active,samples)=job.config
 init=[sizebase(head),view.cost];cap=cap_for(head,view)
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
  if not hasattr(job,'longer'):
   full=prep_long(d,seed,3*((n+2)//3))[-1]
   assert np.array_equal(owner,full[0]) and np.array_equal(active,full[1][:360]) and np.array_equal(samples,full[2][:360])
   job.longer=full
  active,samples=job.longer[1][:n],job.longer[2][:n]
 records=[];prices=[];rates=[];switches=[]
 spent=np.zeros(9,dtype='i8')
 rate=PARS['rates'][m][k]
 for t,(ix,ids)in enumerate(zip(active,samples),1):
  final=np.array(account(m,b,t,init),'i8')
  assert spent[8]+final[8]<=cap
  tx=Link(b);rx=Link(b)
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
 if held:
  low=loc('val',m,b,seed,k)
  assert ticket['files'][low.name]==sha(low)
  ref=loadz(low);assert set(ref)==set(out)
  for field,value in ref.items():assert np.array_equal(value,np.asarray(out[field])),field
  score,p,ce=job.hset.evaluate(view,state[0],state[1],head,state[2])
  out.update(test=score,tpred=p.astype('u1'),tce=ce,ty=job.hset.y.astype('u1'),lock=sha(seal(m,b)))
 dst.parent.mkdir(exist_ok=True,parents=True);tmp=dst.with_suffix('.stage')
 with tmp.open('wb') as f:np.savez_compressed(f,**out)
 tmp.replace(dst);elapsed=time.perf_counter()-init0
 stamp(dst.with_suffix('.json'),dict(size=SZ,task=TASK,seed=seed,method=m,bits=b,k=k,phase=phase,sources=signature(),
    seconds=elapsed,peak=torch.cuda.max_memory_reserved(),sha=sha(dst)))
 print('WIRE_CONTROL',SZ,TASK,phase,m,b,seed,k,n,cap,int(spent[8]),round(elapsed,3),flush=True)
def main():
 p=argparse.ArgumentParser()
 p.add_argument('phase',choices=['val','seal','held'])
 p.add_argument('--methods',nargs='+',choices=CFG,default=CFG)
 p.add_argument('--precisions',nargs='+',type=int,choices=[4,16],default=[4,16])
 p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
 p.add_argument('--idx',nargs='+',type=int,choices=range(7),default=list(range(7)))
 args=p.parse_args()
 which=[(m,b)for m,b in FORM if m in args.methods and b in args.precisions]
 assert which
 if args.phase=='seal':
  for m,b in which:commit(m,b)
  return
 d=None
 for seed in args.seeds:
  job=None
  for m,b in which:
   lock=ROOT/'locks'/f'{args.phase}_{m}_{b}_{seed}.lock'
   lock.parent.mkdir(parents=True,exist_ok=True)
   with lock.open('a')as f:
    try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:continue
    ks=args.idx if args.phase=='val' else [json.loads(seal(m,b).read_text())['choice']]
    for k in ks:
     if done0(loc(args.phase,m,b,seed,k)):continue
     if d is None:d=Last(.135)
     if job is None:job=Paired(args.phase,seed,d)
     run_one(job,m,b,k)
  del job
 print('END_TRANSPORT',SZ,TASK,args.phase,flush=True)
if __name__=='__main__':main()
