"""Independent repetition after other TMC training workers exit. Reverse AB/BA order.
No extrapolation to a dedicated physical machine. No control over unrelated host tenants.
"""
from review_overlap import *
import subprocess
import review_overlap as ov

def idle():
 r=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
 assert not r.stdout.strip(),r.stdout
 return [time.time(),list(os.getloadavg())]

def run(sz,sd,probe,pool,cpus):
 lab='isolated_'+sz+'_'+TASK+f'_{sd}'+('_trial' if probe else '')
 dp=xlog.OUT/(lab+'.json')
 if dp.is_file():
  assert json.loads(dp.read_text())['sha']==pdigest(dp.with_suffix('.npz'));return
 source=ST/f'task30_{sz}_{TASK}_{sd}.npz';info=json.loads(source.with_suffix('.json').read_text())
 assert pdigest(source)==info['sha'] and info['radio']==pdigest(ROOT/'cell/radio.npz')
 radio=b.load(ROOT/'cell/radio.npz')
 bank=taskbank(sd);data=b.load(source)
 ans=[];quant=[idle()]
 seq=[1]if probe else np.random.default_rng(sd+116).permutation(info['profiles']).tolist()
 if sd==62001:seq=[1]+seq
 for k,p in enumerate(seq):
  gc.collect()
  args=(data[f'w{p}'],sd,p,bank,None,radio['prior'][p],radio['mask'][p,0].astype('i4'),sz)
  twin=[]
  for zone in ([None,pool] if (sd+k+1)%2 else [pool,None]):
   rec=release(*args,pool=zone)[0];rec['order']=len(twin)
   twin.append(rec)
  assert twin[0]['wire_sha']==twin[1]['wire_sha']
  if sd==62001 and not k:continue
  ans+=twin;quant.append(idle())
  print('PAIR',sz,TASK,sd,p,[round(r['total_cpu'],1) for r in sorted(twin,key=lambda r:r['cores'])],flush=True)
 assert len(ans)==(2 if probe else 12)
 aux=dict(device=sz,source=pdigest(source),trial=int(probe),kernel=pdigest(Path(kr.__file__)),entry=pdigest(Path(__file__)),
    cpus=cpus,overlap=pdigest(Path(ov.__file__)),order_reversed=True,records=quant,discipline=pdigest(xlog.S/'review_isolated_plan.json'),study=pdigest(xlog.S/'review_overlap_plan.json'))
 xlog.write(lab,dict(series=ans),aux)
if __name__=='__main__':
 cpus=cores();print('Affinity',cpus,flush=True)
 affinity(cpus[0])
 with ThreadPoolExecutor(max_workers=1,initializer=affinity,initargs=(cpus[1],))as pool:
  for sd in ([62001]if'probe'in sys.argv else NS):run(os.environ['CSIZE'],sd,'probe'in sys.argv,pool,cpus)
 print('ISOLATED_DONE',TASK,flush=True)
