"""Causal full-history synchronization: recovery, scheduling, byte counts and local processing.
This is a CPU benchmark of logical protocol processing, not mobile RTT.
"""
from pathlib import Path
import numpy as np,json,hashlib,time,math,sys,os,csv,io,resource,platform
import feedback as f
from collections import Counter
R=Path('/root/tmc190');S=R/'conv360/scripts';OUT=Path('/dev/shm/ftc-review-r1/bench')
OUT.mkdir(parents=True,exist_ok=True)
def dig(p):return hashlib.sha256(p.read_bytes()).hexdigest()
plan=S/'review_plan.json'
assert dig(plan).startswith('d2e640bf8220') and dig(Path(f.__file__))=='6dfb78bb28fd88d821ae589130a861673443c2d25b933b1a949ee2f1385b0ee9'
clock=time.perf_counter_ns
def write(label,info,extra):
 def as_table(positive):
  buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(positive[0]));w.writeheader();w.writerows(positive)
  return np.frombuffer(buf.getvalue().encode('utf8'),dtype=np.uint8)
 p=OUT/(label+'.npz');d=p.with_suffix('.json')
 assert not d.exists() and not p.exists()
 np.savez_compressed(p,**{k:as_table(v) for k,v in info.items()})
 meta=dict(plan=dig(plan),sha=dig(p),code=dig(Path(__file__)),feedback=dig(Path(f.__file__)),host=platform.node(),
           cpu=next(l.strip().split(':')[-1] for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),
           clock='perf_counter_ns',python=sys.version,**extra)
 tmp=d.with_suffix('.stage');tmp.write_text(json.dumps(meta,sort_keys=True));tmp.replace(d)
 print('VERIFIED',label,{k:len(v)for k,v in info.items()},flush=True)
def advance_dp(front,radix,credit,maxres):
 # Independent cost-indexed minimization. Include schedules prepaying earlier than necessary.
 v={}
 for spent,q in front.items():
  total=q*radix
  for b in range(min(credit,f.byte_width(total))+1):
   rem=(total+(1<<(8*b))-1)>>(8*b)
   if rem<=maxres and (spent+b not in v or v[spent+b]>rem):v[spent+b]=rem
 best=maxres+1;out={}
 for k in sorted(v):
  if v[k]<best:out[k]=v[k];best=v[k]
 return out
def verify_one(raw,frames,answers,radices,parts,v,q,tau,room,check):
 # Confirmation: parse an actual current bitmap payload plus the untransmitted high digits.
 # Center sees only earlier public frame contents and transmitted bytes, never the true history.
 n=len(raw[0]);suffix=f.byte_width(q)
 plain=(n*10+7)//8;lim=256**room
 start=clock()
 payload=f.pack_vector(raw[tau],1024).to_bytes(plain,'little')+v.to_bytes(suffix,'little')
 formed=clock()
 fresh=f.unpack_vector(int.from_bytes(payload[:plain],'little'),1024,n)
 tail=int.from_bytes(payload[plain:],'little')
 rank=f.recover(radices[:tau],parts,tail,lim);ds=[]
 for w in radices[:tau]:
  rank,d=divmod(rank,w);ds.append(d)
 assert not rank and len(payload)<=plain+room
 step=clock()
 result=[]
 if check:
  state=[0]*n
  for r,num in zip(answers,ds):
   state,m=f.decode_round(state,r,num);result.append(m)
 done=clock()
 assert fresh==raw[tau] and (not check or result==raw[:tau])
 return ds,[(v1-v0)/1e6 for v0,v1 in zip([start,formed,step],[formed,step,done])]
def audit(mask,label,index,caps,long=True):
 T,N,K=mask.shape
 assert (T,K)==(24,10)
 before=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 t0=clock()
 raw,frames,reports,ws,digits,seconds=f.path_col(mask)
 t1=clock()
 # Build the center's public tables from the bitstream, no knowledge of individual labels.
 a0=[N]+[0]*131;public=[];pubwidth=[]
 for t,p in enumerate(frames,1):
  j,y,w,n2,a0=f.public_decode(a0,p,t)
  public.append((j,y,w,n2));pubwidth.append(w)
 assert ws==pubwidth
 publicms=(clock()-t1)/1e6
 ack=[len(e)-12 for e in frames];plain=(N*10+7)//8
 loss=100*(1.-float(mask.mean()))
 base=dict(family=label,panel=index,n=N,loss=loss,mask_hash=f.arr_digest(raw),plain=plain)
 ledger=[];steps=[];test=[]
 for t in range(24):
  steps.append(dict(**base,t=t+1,report=ack[t],radix=str(ws[t]),pack_ms=seconds[t]*1000))
 # Check all actual bytes/recovered digits at every cap. Full decode once per unique history and tau.
 # No candidate label or client-specific side information is used in decoding.
 decoded_ok=set()
 for B in sorted(caps,reverse=True):
  room=B-plain;lim=1<<(8*max(0,room))
  q=1;z=0;parts=[];prod=1;front={0:1};payments=[];total=0;peak=0;covered=True
  for t in range(1,T):
   k=t-1;prod*=ws[k];width=f.byte_width(prod)
   common=dict(**base,cap=B,tau=t,room=room,full_width=width,raw_wire=N*41+40+plain,
        no_pre=plain+width,naive_extra=max(0,math.ceil((plain+width)/B)-1),
        no_pre_ok=int(plain+width<=B and max(ack[:t])<=B))
   vals=dict(paid=-1,b=-1,tail=-1,ack_payload=-1,ack_wire=-1,peak=-1,cum_payload=-1,cum_feedback=-1,
              cum_system=-1,lower=-1,dp=-1,feasible=0,excess=-1,update_us=-1,encode_ms=-1,unrank_ms=-1,decode_ms=-1,processing_ms=-1)
   if room>=0:
    start=clock()
    q,z,p=f.advance(q,z,ws[k],digits[k],lim);parts.append(p);payments.append(len(p))
    us=(clock()-start)/1.e3
    covered=covered and ack[k]+len(p)<=B
    b=f.byte_width(q);peak=max(peak,ack[k]+len(p));total+=ack[k]+len(p)
    charge=total+b+(T-t)*plain
    front=advance_dp(front,ws[k],B-ack[k],lim)
    dp=min(front) if front else -1
    vals.update(b=len(p),paid=sum(payments),tail=b,ack_payload=b+plain,ack_wire=b+plain+40,peak=max(peak,b+plain),
        cum_payload=charge,cum_feedback=charge+(41*N+40)*T,cum_system=charge+(8432+41*N+40)*T,
        lower=max(0,width-room),dp=dp,feasible=int(covered),update_us=us)
    if covered:
     assert dp>=0
     check=t not in decoded_ok or (label=='gnb' and N==24)
     ds,times=verify_one(raw,frames,public,pubwidth,parts,z,q,t,room,check)
     assert digits[:t]==ds;decoded_ok.add(t)
     vals.update(excess=sum(payments)-dp,encode_ms=times[0],unrank_ms=times[1],
       decode_ms=times[2] if check else -1,processing_ms=sum(times)if check else -1)
     assert vals['excess']>=0 and vals['peak']<=B and vals['tail']<=room
    assert vals['paid']>=vals['lower']
   ledger.append(dict(**common,**vals))
 peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 test.append(dict(**base,raw_history_B=plain*24,group_history_B=sum(ack),observation_peak_kib=peak,
             before_peak_kib=before,history_ms=(t1-t0)/1e6,public_ms=publicms))
 return steps,ledger,test
def execute(job):
 g=R/'data/panels.npz';c=R/'cell/radio.npz';masks=[];extra={}
 if job.startswith('size'):
  n=int(job[4:]);assert n in (12,24,48,96)
  with np.load(g)as z:
   src=z['mask'];assert len(set(z['ids'].flat))==360 and src.shape==(15,24,24,10)
  extra['source']=dig(g)
  for p in range(15):
   mask=np.concatenate([src[(p+j)%15] for j in range(max(n//24,1))])
   if n==12:
    ids=np.arange(24).reshape(3,8);rng=np.random.default_rng(1789)
    ids=np.sort(np.stack([rng.permutation(x)for x in ids]).T.ravel()[:12]);mask=mask[ids]
   assert len(mask)==n
   masks.append((mask.transpose(1,0,2),'gnb',p,[64,96,128,192,256]))
 elif job=='deadlines':
  extra['source']=dig(c)
  with np.load(c)as z:
   for p in range(6):
    a=3*p;D=z['delays'][a][:,:,z['opportunities'][0]]
    assert np.array_equal(D,z['delays'][a+2][:,:,z['opportunities'][0]])
    for limit in [20,25,30,40,50]:
     mask=(D<=limit).astype('i4')
     if limit in [25,30,40]:
      t=a+[25,30,40].index(limit);assert np.array_equal(z['mask'][t,0],mask)
     masks.append((mask.transpose(1,0,2),'cell'+str(limit),p,[128]))
 elif job=='synthetic':
  for i in range(6):
   u=np.random.default_rng(20261222+i).random((24,24,10))
   for rate in (0,5,10,20,30):
    masks.append(((u*100>=rate).astype('i4'),'iid'+str(rate),i,[128]))
 else:raise ValueError(job)
 data=[[],[],[]];t0=clock()
 for m in masks:
  rows=audit(*m)
  for x,y in zip(data,rows):x.extend(y)
  print('SERVICE',job,m[2],round((clock()-t0)/1e9,1),flush=True)
 write(job,dict(zip(['frames','ack','cost'],data)),dict(seconds=(clock()-t0)/1e9,**extra))
if __name__=='__main__':
 if not (OUT/(sys.argv[1]+'.json')).exists():execute(sys.argv[1])
