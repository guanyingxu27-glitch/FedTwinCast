if not __debug__:raise SystemExit('Run with assertions enabled')
import cpu_cost as e
import rules
from cpu_cost import *
from rules import one_test,mincost,get_candidates
narrowed=rules.narrowed
assert narrowed is iv.fast

def standalone(self,plan,forecast,raw,C,w):
 L,D=self.pair
 self.g=qd.contributions(plan,self.p,w,self.pair)
 _,_,self.support,self.certs=dense_coeff(raw,forecast,C,w,self.ix,self.p.label,L,D,self.k,self.p)
 picks=[];profits=[]
 for k,r in enumerate(self.labels):
  ids=np.flatnonzero(self.k==k)
  G=self.g.rows(ids);multiplicity=self.p.weight[ids];ixs=self.ix[ids]
  envelope=self.certs[ids];effect=self.support[ids]
  active=int(PH[np.unique(raw.pos[(self.orig[k]!=self.edit[k]).any(-1)])].sum())
  scores=multiplicity@G.utility()/sum(multiplicity)
  legal=IDS[(IDS&active)==IDS]
  order=legal[np.argsort(-scores[legal],kind='stable')]
  def resolve(i,m,sel,refval):
   if not (effect[i]&ALL[m&sel].astype(bool)).any():return 1
   if refval>envelope[i]:return 1
   if refval< -envelope[i]:return 0
   key=(k,i,m,m&sel)
   if key in self.seen:return self.seen[key]
   self.metrics['refined_pairs']+=1
   for precision in [53,128,256]:
    lo,hi=narrowed(raw,forecast[ixs[i]],C,w,ids[i],L[k],D[k],int(r),m,sel,precision)
    if lo>=0 or hi<0:
     self.metrics['interval_'+str(precision)]+=1
     self.seen[key]=int(lo>=0);return self.seen[key]
   self.metrics['ambiguous_pairs']+=1;self.seen[key]=-1
   return -1
  def screen(sel,cur):
   if sel==0:return 1,0,0
   v,i,m=one_test(cur,sel)
   if v< -envelope[i]:return 0,i,m
   if v>=max(envelope):return 1,i,m

   for j in range(len(ids)):
    code=int((effect[j]@PH))&sel
    if not code:continue
    vv,_,mm=one_test(cur.rows([j]),code)
    if vv< -envelope[j]:return 0,j,mm
    if vv>=envelope[j]:continue
    x=mincost(cur.rows([j]),sel)[0]
    flags=np.flatnonzero(((IDS&code)!=0)&(x<=envelope[j]))
    for m1 in flags[np.argsort(x[flags])]:
     ok=resolve(j,int(m1),sel,float(x[m1]))
     if ok!=1:return ok,j,int(m1)
   return 1,0,0
  chosen,trials,unresolved=get_candidates(G,active,order,screen)
  self.metrics['screenings']+=trials
  self.metrics['unresolved_selected_groups']+=unresolved
  picks.append(chosen)
  profits.append(scores[chosen]*sum(multiplicity))
 assert not self.metrics['unresolved_selected_groups']
 self.codes={4:np.asarray(picks)}
 self.scores={4:np.asarray(profits)}
def separated(last,frame,C,w,t,obs,pre,order):
 row,wire,pkt=frame
 iv.shared.clear();iv.recent=None;iv.stats.clear()
 start=clock()
 z=snapshot(row,reverse(last,obs,pkt,C),pkt,C,w)
 out={'replay_fit_ms':(clock()-start)/1e6}
 for m in order:
  tick=clock()
  if m=='local':out[m]=local(wire,C,t)
  if m=='single':
   ctl=single(z,row,pkt,w);finish=clock()
   out[m]=serial(row,t,wire,ctl,3)[2]
  if m=='ftc':
   standalone(z,row,pre,pkt,C,w);finish=clock()
   out[m]=serial(row,t,wire,z,4)[2]
  done=clock()
  if m=='local':out['local_ms']=(done-tick)/1e6
  else:
   out[m+'_test_ms']=(finish-tick)/1e6
   out[m+'_pack_ms']=(done-finish)/1e6
 out.update(groups=len(z.labels),screens=int(z.metrics['screenings']),fills=int(iv.stats['fills']),mpfr=int(iv.stats['mpfr']))
 return out
def key(row):return tuple(str(row[x])for x in ['model','task','n','t','hash_ftc','hash_single','hash_lp'])
def paired_clock(path,n,loops):

 global t,selected
 m=json.loads(path.with_suffix('.json').read_bytes())
 assert m['sha']==pdigest(path)
 model=m['size'];task=m['task']
 assert m['panel']==0 and m['seed']==62001
 frame=b.load(path)
 selected=set(map(int,frame['t']))if n==24 else {14,60,180,360}
 e.selected=selected
 assert n in [12,24,26,48,96]
 bits,ids=cap.panel(0,n);radio=bits.transpose(1,0,2).astype('i4')
 limit=(1112-41*n if n in (25,26) else 128)
 payload=schedule(radio,limit)
 prefix=empty_state(n);packets=[];cpurows=[]
 w=frame['w']
 for t in sorted(selected):
  e.t=t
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
   output=separated(packets,entry,C,w,t,obs,pre,permute(['local','single','ftc'],rep+t))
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
  print('CELL',model,task,n,t,round(rx['ftc_ms'],1),round(rx['single_ms'],1),round(rx['local_ms'],1),flush=True)
 return cpurows
if __name__=='__main__':
 which=sys.argv[1];n=int(sys.argv[2]);loops=3
 infile=here/'clock_inputs'/(which+'.npz')
 where=here/'solo';where.mkdir(exist_ok=True)
 target=where/(infile.stem+'_'+str(n)+'.npz')
 original=here/'cpu'/target.name
 assert not target.exists()
 refer=json.loads(original.with_suffix('.json').read_bytes())
 assert pdigest(original)==refer['sha'] and pdigest(infile)==refer['source']
 assert refer['src']==pdigest(Path(e.__file__)) and refer['cpu']==cpu
 assert all(pdigest(Path(sys.modules[k].__file__))==val for k,val in refer['libs'].items())
 assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
 assert all(os.sched_getaffinity(int(j))=={cpu} for j in os.listdir('/proc/self/task'))
 with np.load(original) as zz:
  refrows=list(csv.DictReader(io.StringIO(zz['server'].tobytes().decode())))
 timer=time.time_ns()
 cpurows=paired_clock(infile,n,loops)
 assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
 assert list(map(key,cpurows))==list(map(key,refrows))
 assert all(int(x['screens'])==y['screens'] for x,y in zip(refrows,cpurows))
 np.savez_compressed(target,server=encode(cpurows))
 info=dict(src=pdigest(Path(__file__)),replay=refer['src'],libs=refer['libs'],cpu=cpu,cpu_model=refer['cpu_model'],loadend=os.getloadavg(),loops=loops,sha=pdigest(target),source=pdigest(infile),standard=refer['sha'],start=timer,wall_s=(time.time_ns()-timer)/1e9)
 target.with_suffix('.json').write_text(json.dumps(info,sort_keys=True))
 print('VERIFIED',target.name,info['wall_s'],flush=True)
