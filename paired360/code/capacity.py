if not __debug__:raise SystemExit('Run with assertions enabled')
import os,sys,csv,time,json,hashlib,math,resource,io,concurrent.futures as futures
from pathlib import Path
import numpy as np
import feedback as f
here=Path('/root/tmc190')
base=here/'paired360'
file=here/'conv360/analysis/masks360.npz'
out=base/'capacity'
out.mkdir(exist_ok=True)
def sig(x):return hashlib.sha256(x.read_bytes()).hexdigest()
protocol=json.loads((base/'code/protocol.json').read_bytes())
assert sig(file)==protocol['masks']and sig(Path(f.__file__))==json.loads((base/'binding.json').read_bytes())['runtime']['src/feedback.py']
archive=np.load(file)
m=archive['observed'];ids=archive['ids'];cost=archive['feedback']
assert m.shape==(15,24,360,10)and len(set(ids.flatten()))==360
def panel(i,n):
 loc=np.arange(24).reshape(3,8)
 extra=np.stack([np.random.default_rng(1789+h).permutation(v)for h,v in enumerate(loc)]).T.flatten()
 if n<24:ix=ids[i,np.sort(extra[:n])];mask=m[i,np.sort(extra[:n])]
 elif n==24:ix=ids[i];mask=m[i]
 else:
  parts=[(i+j)%15 for j in range(n//24)];ix=ids[parts].reshape(-1);mask=m[parts].reshape(-1,360,10)
  if n%24:
   keys=np.sort(extra[:n%24]);nextp=(i+len(parts))%15
   ix=np.r_[ix,ids[nextp,keys]];mask=np.concatenate((mask,m[nextp,keys]))
 assert len(set(ix))==n
 return mask.transpose(1,0,2),list(map(int,ix))
def scan(job):
 i,n=job
 name=out/f'n{n}_p{i:02d}.npz'
 if name.with_suffix('.json').is_file():
  h=json.loads(name.with_suffix('.json').read_bytes())
  assert sig(name)==h['sha']and sig(Path(__file__))==h['src']
  return
 t0=time.perf_counter();a,roster=panel(i,n);T=len(a)
 prev=[n]+[0]*131;group=[0]*n;frames=[];raw=[];ws=[];ds=[];reps=[];check=[]
 tm=[];over=None
 for t,y in enumerate(a,1):
  st=time.perf_counter_ns()
  col=f.observation(y,t)

  counts=f.LABEL[f.CODE[np.asarray(col)]][:,1:].sum(0)
  if np.max(counts)>255:
   over=[t,*list(map(int,counts))];break
  msg,tab,js=f.make(group,col,t)
  table,h,w,n2,prev=f.public_decode(prev,msg,t)
  assert table==tab
  j,r=f.columns(group,tab,js)
  _,u=f.fillings(js,h,col)
  digit=r*n2+u
  assert 0<=digit<w
  group=[f.target('preceding',x,y)for x,y in zip(group,j)]
  tm.append((time.perf_counter_ns()-st)/1e6)
  raw.append(col);reps.append((table,h,w,n2));ws.append(w);ds.append(digit)
  frames.append(len(msg)-12)
 prev=[0]*n
 for report,digit,rawv in zip(reps,ds,raw):
  prev,truth=f.decode_round(prev,report,digit)
  assert truth==rawv
 plain=(10*n+7)//8;fixed=8432+41*n+40;strict=9584-fixed
 caps=sorted({strict,128} | ({30,32,40,48,64,96,192,256}if n==24 else set()))

 for t in range(len(raw)+1,T+1):raw.append(f.observation(a[t-1],t))
 rows=[];headers='n panel payload tau observed remain report old_no_prepay prepaid paid tail current peak cumulative raw_cumulative eligible online no_prepay verified'.split()
 diff=cost[i]
 for cap in caps:
  room=cap-plain
  if room<0:continue
  lim=256**room;z=0;q=1;parts=[];high=0;full=1;total=0;extra=0;prevmax=0
  for t,(w,d)in enumerate(zip(ws[:359],ds),1):
   q,z,s=f.advance(q,z,w,d,lim);parts.append(s)
   used=frames[t-1]+len(s);total+=used;extra+=len(s)
   full*=w;high=max(high,used);prevmax=max(prevmax,frames[t-1]);naive=f.byte_width(full)
   tail=f.byte_width(q);peak=max(high,plain+tail);correct=int(peak<=cap);ok0=int(max(prevmax,naive+plain)<=cap)
   cumulative=360*fixed+total+tail+(T-t)*plain
   if n==24 and t==12 and cap==128:
    assert total==sum(diff[:12]-1024)and tail+plain==diff[12]-1024 and cumulative==8432*360+diff.sum()
   verify=0
   if correct and (cap in [strict,128] or t in [1,12,60,120,240,359]):
    packed=f.pack_vector(raw[t],1024).to_bytes(plain,'little')+z.to_bytes(tail,'little')
    got=f.unpack_vector(int.from_bytes(packed[:plain],'little'),1024,n)
    rebuilt=f.recover(ws[:t],parts,int.from_bytes(packed[plain:],'little'),lim)
    reverse=[]
    for j in ws[:t]:
     rebuilt,bits=divmod(rebuilt,j);reverse.append(bits)
    assert not rebuilt and reverse==ds[:t]and got==raw[t]and len(packed)<=cap
    verify=1
   rows.append((n,i,cap,t,plain,room,frames[t-1],naive,extra,len(s),tail,tail+plain,peak,cumulative,360*(fixed+plain),int(fixed+cap<=9584),correct,ok0,verify))
 with name.with_suffix('.tmp').open('wb')as f0:np.savez_compressed(f0,ledger=np.asarray(rows,dtype='i8').reshape(-1,len(headers)),columns=np.asarray(headers),roster=roster,raw_ids=ids[i],frames=frames,ms=tm,digitbits=[f.byte_width(w)for w in ws])
 name.with_suffix('.tmp').replace(name)
 info=dict(n=n,i=i,fixed=fixed,room=strict-plain,first_unrepresentable=over,groups=len(ws),T=T,plain=plain,cap=strict,sha=sig(name),masks=sig(file),src=sig(Path(__file__)),mode='recombined' if n>24 else 'recorded subset',seconds=time.perf_counter()-t0,peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 name.with_suffix('.json').write_text(json.dumps(info,sort_keys=True))
 print('OK',n,i,len(rows),round(info['seconds'],3),over,flush=True)
if __name__=='__main__':
 selected=[int(x)for x in sys.argv[1:]]
 assert set(selected)<={12,24,25,26,27,32,48,96}
 with futures.ProcessPoolExecutor(max_workers=5)as pool:list(pool.map(scan,[(i,n) for n in selected for i in range(15)]))
 print('CHECKED',selected)
