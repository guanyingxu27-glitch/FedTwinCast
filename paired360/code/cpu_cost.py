if not __debug__:raise SystemExit('Run with assertions enabled')
from pathlib import Path
import os,sys,time,platform,resource,json,gc,collections,csv,io,subprocess,hashlib
from types import SimpleNamespace
cores=sorted(os.sched_getaffinity(0));cpu=cores[-1]
os.sched_setaffinity(0,{cpu})
assert all(os.environ.get(v)=='1' for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'))
from cellular import *
import feedback as f
import iv
iv.install()
import capacity as cap
clock=time.perf_counter_ns
here=Path('/root/tmc190/paired360')
out=here/'cpu';out.mkdir(exist_ok=True)
def snapshot(plan,replay,pkt,C,w):
 p,inv,ix=replay
 z=Decision.__new__(Decision)
 labels,k,mat=qd.labels_of(p);pair=qd.propose(plan,p)
 z.labels=labels;z.k=k;z.inv=inv;z.ix=ix;z.p=p;z.pair=pair
 z.codes=[];z.scores=[];z.hist=[];z.records=False;z.seen={};z.metrics=collections.Counter();z.stat=collections.Counter()
 z.orig,z.edit=code_values(pkt,labels,pair)
 return z
def check(z,plan,pre,pkt,C,w,prunecheck=False):
 z.g=qd.contributions(plan,z.p,w,z.pair);z.setup=(pkt,C,w,pre,None)
 z.ref,fp,z.support,z.certs=dense_coeff(pkt,pre,C,w,z.ix,z.p.label,*z.pair,z.k,z.p)
 for j,r in enumerate(z.labels):z.group(j,r,prunecheck)
 z.codes=np.array(z.codes).T;z.scores=np.array(z.scores).T
 return z

def split(m,parts):
 if m=='fedtwincast':
  pairs=[dual.unpack(f,t,j) if f else ((),None,None) for j,f in enumerate(parts,1)]
  return [p[1] for p in pairs],[p[2] for p in pairs],None
 if m=='local_projection':return lp.receive(parts,t)
 return parts,None,None
def status(old,got):return got if got else (11 if old else 0)
def ref(m,parts,st,mask,weight):
 x,v,k=st
 orig,alt,codes=split(m,parts)
 y,d,last,n=b.sparse_payload(orig,t,b.CFG,x,v,k)
 if m=='fedtwincast':
  work=b.sparse_payload(alt,t,b.CFG,x,v,k)[0]
 elif m=='local_projection':
  work=lp.sweep(y[None],lp.grouped(orig,t),codes,mask[None],weight)[0][0]
 else:work=y
 return y,d,status(k,last),work
def fused(m,parts,st,mask,weight):

 X,V,r=st
 orig,alt,codes=split(m,parts)
 vel=V*b.CFG.rho();u=X+vel;y=u.copy();work=None
 dup=set();last=0;local=[]
 ft=m=='fedtwincast';proj=m=='local_projection'
 for j,f in enumerate(orig,1):
  if f is None:continue
  _,control=dual.parse(f,t,j,b.VER)
  if control>>16:raise ValueError('unexpected control')
  last=j
  for h,(row,q,a) in enumerate(lp.atoms(f)):
   if row in dup:raise ValueError('duplicate row')
   dup.add(row)
   o=28+192*h;g=row//32
   l=f[o+1+r];d=f[o+12+r]if r else 0
   pos=q@u[g]
   inc=np.outer(q,(l/b.LAM)*a-(d/b.DEL)*pos)
   if ft:
    f1=alt[j-1];lp1=f1[o+1+r];d1=f1[o+12+r]if r else 0
    if lp1!=l or d1!=d:
     if work is None:work=y.copy()
     work[g]+=np.outer(q,(lp1/b.LAM)*a-(d1/b.DEL)*pos)
    elif work is not None:work[g]+=inc
   if proj and codes[row]!=lp.MISS:local.append((g,q,a,codes[row]))
   y[g]+=inc;vel[g]+=float(b.CFG.velocity)*inc
 if local:
  lo,hi=lp.bounds([z[3] for z in local])
  for j,(g,q,a,_)in enumerate(local):
   den=(a@a)*(q@q)
   if den<=0:continue
   now=(q@(y if work is None else work)[g])@a/den
   step=min(hi[j],max(lo[j],now))-now
   if step:
    if work is None:work=y.copy()
    work[g]+=np.outer(q,a*step)
 return y,vel,status(r,last),y if work is None else work

def restore(v,t):
 frames=decodewire(v);pkt=Packet.parse(frames,t)
 bl=np.frombuffer(b''.join(f0[28:]for f0 in frames),'i1').reshape(41,192)
 raw=np.zeros((8,32,32),'i1')
 Q=np.zeros((8,32,32));m=np.zeros((8,32,256));lam=np.zeros((12,8,32));d=np.zeros_like(lam)
 g=pkt.block;r=pkt.col
 Q[g,:,r]=pkt.Q;raw[g,:,r]=bl[:,24:56]
 m[g,r]=pkt.A;lam[:,g,r]=pkt.l;d[:,g,r]=pkt.d
 row=b.Message(Q,raw,m,lam,d,g,r,pkt.pos+1,None,None)
 assert b.encode(row,t)==frames
 return row,frames,pkt
def single(z,row,pkt,w):

 g=qd.contributions(row,z.p,w,z.pair);picks=[];scores=[]
 for j,r in enumerate(z.labels):
  ids=np.flatnonzero(z.k==j);weights=z.p.weight[ids];G=g.rows(ids)
  score=weights@G.utility()/sum(weights)
  active=np.unique(pkt.pos[(z.orig[j]!=z.edit[j]).any(-1)])
  bitmask=int(PH[active].sum())
  bad=(G.a+np.diagonal(G.b+G.c,axis1=1,axis2=2)<0).any(0)
  allow=IDS[((IDS&bitmask)==IDS)&~(ALL[:,bad].any(1))]
  u=int(allow[np.argmax(score[allow])]);picks.append(u);scores.append(score[u]*sum(weights))
 return SimpleNamespace(labels=z.labels,pair=z.pair,codes={3:np.array(picks)},scores={3:np.array(scores)})
def local(frames,y,t):
 q=lp.grouped(frames,t);codes,_=lp.make_codes(q,y)
 offered=[lp.embed(f0,t,j,codes)for j,f0 in enumerate(frames,1)]
 assert sum(map(len,offered))+280==8432
 return offered
def empty_state(n):
 a=np.zeros((n,8,32,256))
 return a,a.copy(),np.zeros(n,'i4')
def schedule(rx,limit):
 n=len(rx);l=(10*n+7)//8;maxr=256**(limit-l)
 raw,messages,reports,ws,ds,_=f.path_col(rx.transpose(1,0,2))
 k,v=1,0;parts=[];dct={}
 for i,(w,r) in enumerate(zip(ws,ds),1):
  if i+1 in selected:dct[i+1]=(parts.copy(),v,f.byte_width(k),maxr,ws[:i-1],reports[:i-1])
  k,v,p=f.advance(k,v,w,r,maxr)
  assert len(messages[i-1])-12+len(p)<=limit
  parts.append(p)
 return dct
def input_ack(cold,n,provided,bits,packets,previous):
 k=len(packets)
 if cold:parts,v,tail,lim,ws,d0=provided
 plain=(10*n+7)//8
 c0=clock()
 last=f.observation(bits[:,-1],k)
 new=f.pack_vector(last,1024).to_bytes(plain,'little')
 if cold:new+=v.to_bytes(tail,'little')
 c1=clock()
 truth=f.unpack_vector(int.from_bytes(new[:plain],'little'),1024,n)
 if cold:
  olddata=f.recover(ws,parts,int.from_bytes(new[plain:],'little'),lim)
  prior=[0]*n;known=[]
  for report,width in zip(d0,ws):
   olddata,d=divmod(olddata,width);prior,masks=f.decode_round(prior,report,d);known.append(masks)
  assert not olddata
  known.append(truth)
  obs=ALL[np.asarray(known).T].astype('i4')
 else:obs=np.concatenate([bits[:,:-1],ALL[np.asarray(truth)].astype('i4')[:,None]],1)
 c2=clock()
 if cold:
  state=empty_state(n)
  for j,pkt in enumerate(packets):state=pkt.forward(state,obs[:,j])
 else:state=packets[-1].forward(previous,obs[:,-1])
 pred=state[0]+RHO*state[1]
 c3=clock()
 assert np.array_equal(obs,bits)
 return state,pred,obs,np.diff([c0,c1,c2,c3])/1e6
def shot(last,frame,C,w,t,obs,pre,order):
 row,wire,pkt=frame
 mid=clock()
 z=snapshot(row,reverse(last,obs,pkt,C),pkt,C,w)
 out={'replay_fit_ms':(clock()-mid)/1e6}
 for m in order:
  tick=clock()
  if m=='local':out[m]=local(wire,C,t)
  if m=='single':
   ctl=single(z,row,pkt,w);finish=clock()
   out[m]=serial(row,t,wire,ctl,3)[2]
  if m=='ftc':
   check(z,row,pre,pkt,C,w);finish=clock()
   out[m]=serial(row,t,wire,z,4)[2]
  done=clock()
  if m=='local':out['local_ms']=(done-tick)/1e6
  else:
   out[m+'_test_ms']=(finish-tick)/1e6
   out[m+'_pack_ms']=(done-finish)/1e6
 assert np.array_equal(z.codes[3],ctl.codes[3]) and np.array_equal(z.scores[3],ctl.scores[3])
 assert not z.metrics['unresolved_selected_groups']
 out.update(groups=len(z.labels),screens=int(z.metrics['screenings']))
 return out
def wirehash(frames):return hashlib.sha256(b''.join(frames)).hexdigest()
def on_device(rec,st,rx,C,w,arms,predicted,loops):
 out=[]
 for j,r in enumerate(rx):
  refst=tuple(v[j]for v in st);mask=r.astype('i4')
  blob={k:[p if ok else None for p,ok in zip(frames,r)]for k,frames in arms.items()}
  for i in range(-1,loops):
   vals={}
   for tag in permute(list(arms),j+i+t):
    system={'original':'original','ftc':'fedtwincast','single':'fedtwincast','local':'local_projection'}[tag]
    feed=blob[tag]
    start=clock()
    u,v,k,s=fused(system,feed,refst,mask,w)
    stamp=clock()
    vals[tag+'_ms']=(stamp-start)/1e6
    if i<0:
     exact=ref(system,feed,refst,mask,w)
     assert all(np.max(abs(np.asarray(a)-b0))<1e-9 for a,b0 in zip((u,v,k,s),exact))
     np.testing.assert_allclose(wb(s-C,w),predicted[['original','single','ftc','local'].index(tag),j],rtol=1e-11,atol=1e-8)
   if i>=0:out.append(dict(**rec,trial=i,client=j,packets=int(mask.sum()),**vals))
 return out
def permute(v,i):
 k=i%len(v)
 return v[k:]+v[:k]
def one(path,n,loops,debug):
 global t,selected
 m=json.loads(path.with_suffix('.json').read_bytes())
 assert m['sha']==pdigest(path)
 model=m['size'];task=m['task']
 assert m['panel']==0 and m['seed']==62001
 frame=b.load(path)
 selected=set(map(int,frame['t']))if n==24 else {14,60,180,360}
 if debug:selected={14,60,360}
 assert n in [12,24,26,48,96]
 bits,ids=cap.panel(0,n);radio=bits.transpose(1,0,2).astype('i4')
 limit=(1112-41*n if n in (25,26) else 128)
 payload=schedule(radio,limit)
 prefix=empty_state(n);packets=[];cpurows=[];devrows=[];coldrows=[]
 w=frame['w']
 for t in sorted(selected):
  idx=list(frame['t']).index(t);C=frame['C'][idx]
  while len(packets)<t-1:
   j=len(packets)
   if packets:prefix=packets[-1].forward(prefix,radio[:,j-1])
   packets.append(Packet.parse(decodewire(frame['frames'][j]),j+1))
  entry=restore(frame['frames'][t-1],t)
  rec=dict(model=model,task=task,n=n,t=t,seed=m['seed'],panel=0,cap=int(limit),cold=int(t==14),history=t-1)
  last_ids=radio[:,:t-1]
  previous=None
  for rep in range(-1,loops):
   gc.collect()
   state,pre,obs,fees=input_ack(t==14,n,payload[t],last_ids,packets,prefix)
   output=shot(packets,entry,C,w,t,obs,pre,permute(['local','single','ftc'],rep+t))
   wires={'original':entry[1]}
   for k in ('single','ftc','local'):wires[k]=output.pop(k)
   checks=[wirehash(v)for v in wires.values()]
   if n==24:assert checks[:3]==[v.tobytes().hex()for v in frame['wire'][idx]],('different policy',model,task,t)
   if previous is not None:assert previous==checks
   previous=checks
   if rep>=0:
    common=fees.sum()+output['replay_fit_ms']
    rx=dict(**rec,trial=rep,**output,obs_ms=fees[0],recover_ms=fees[1],state_ms=fees[2],
        common_ms=common,single_ms=common+output['single_test_ms']+output['single_pack_ms'],
        ftc_ms=common+output['ftc_test_ms']+output['ftc_pack_ms'],peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        hash_ftc=checks[2],hash_single=checks[1],hash_lp=checks[3])
    cpurows.append(rx)
   if t in (14,60,180,360)and rep>=0:
    if t>14:
     cold,cpre,co,rr=input_ack(True,n,payload[t],last_ids,packets,None)
     assert all(np.array_equal(k,l)for k,l in zip(state,cold))and np.array_equal(obs,co)and np.array_equal(pre,cpre)
    else:rr=fees
    coldrows.append(dict(**rec,trial=rep,form_ms=rr[0],restore_ms=rr[1],rebuild_ms=rr[2],warm_path_ms=fees.sum(),switch_path_ms=rr.sum()))
  if n==24:devrows.extend(on_device(rec,state,radio[:,t-1],C,w,wires,frame['loss'][idx],loops))
  print('CELL',model,task,n,t,round(rx['ftc_ms'],1),round(rx['single_ms'],1),round(rx['local_ms'],1),flush=True)
 return cpurows,coldrows,devrows
def encode(rows):
 if not rows:return np.array([],dtype='u1')
 buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 return np.frombuffer(buf.getvalue().encode(),dtype='u1')
if __name__=='__main__':
 infile=here/'clock_inputs'/(sys.argv[1]+'.npz');n=int(sys.argv[2]);debug='--check' in sys.argv
 timer=time.time_ns();fout=out/(('pilot_'if debug else '')+infile.stem+'_'+str(n)+'.npz')
 assert not fout.exists()
 lib=dict((key,pdigest(Path(sys.modules[key].__file__)))for key in ('iv','rules','dual','cellular','quadratic','panels','feedback','local_projection','capacity','baseline','reference','broadcast'))
 info=dict(src=pdigest(Path(__file__)),libs=lib,source=pdigest(infile),n=n,pilot=debug,cpu=cpu,cpu_model=next(k.split(':',1)[-1].strip()for k in Path('/proc/cpuinfo').read_text().splitlines() if k.startswith('model name')),python=sys.version,numpy=np.__version__,hostname=platform.node(),loadstart=os.getloadavg(),loops=1 if debug else 3)
 assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
 assert all(os.sched_getaffinity(int(j))=={cpu} for j in os.listdir('/proc/self/task'))
 cpurows,coldrows,devrows=one(infile,n,info['loops'],debug)
 assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
 np.savez_compressed(fout,server=encode(cpurows),cold=encode(coldrows),receiver=encode(devrows))
 info.update(sha=pdigest(fout),loadend=os.getloadavg(),start=timer,wall_s=(time.time_ns()-timer)/1e9)
 fout.with_suffix('.json').write_text(json.dumps(info,sort_keys=True))
 print('MEASURED',fout.name,info['wall_s'],flush=True)
