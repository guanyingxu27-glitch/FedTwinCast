"""Post-review shared-test audit, only the frozen CellReplay v24 / 30 ms settings.
All receivers run inference on each held-out request with the same final layer, head,
packet stream and cache in the original primary analysis. Record predictions, never logits
used for selection. No actor/weight/label changes, no training.
"""
from inference import *
import review_sync as rk
import resource,gc
SRC=Path('/dev/shm/ftc-verify-input')
OUT=rk.OUT
order=RULES+['local_projection']+list(LINKS)+['complete']
def recompute(bank,raw,profile,other,tags):
 frames=raw[f'w{profile}']
 radio=np.load(ROOT/'cell/radio.npz')['mask'][profile]
 st=b.initial(24,bank)
 both=other.stream(radio[1],radio[2])
 for t in range(1,25):
  parts=decodewire(frames[t-1]);pack=Packet.parse(parts,t)
  step,extra,_=next(both);assert step==t
  actual=radio[0][:,t-1]
  before=st;st=pack.forward(before,actual)
 Y=[]
 for j in range(5):
  old,new=raw_alt(raw[f'u{profile}'][j],24)
  assert all(np.array_equal(a,v)for a,v in zip(st,old.forward(before,actual)))
  Y.append(new.forward(before,actual)[0])
 assert np.array_equal(Y[0],st[0])
 groups,codes=local_bytes(parts,bank.C[24],24)
 loc,_,_=paired_work(st[0],groups,codes,actual,bank,bank.C[24])
 Y=Y+[loc]+list(extra)
 loss=np.array([wb(g-bank.C[24],bank.weight)for g in Y]+[np.zeros(24)])
 np.testing.assert_allclose(loss,raw[f'l{profile}'],rtol=1e-12,atol=1e-8)
 assert (loss[4]<=loss[0]).all()
 return [bank.decode(x)for x in Y]+[np.repeat(bank.z['B'][24:25],24,axis=0)],loss
def draw(y,sd):
 rng=np.random.default_rng(738200+sd)
 for j in range(1000):
  p=np.empty_like(y)
  for cl in np.unique(y):
   ids=np.flatnonzero(y==cl)
   mass=rng.dirichlet(np.full(24,.35));p[ids]=rng.choice(24,len(ids),p=mass)
  if np.bincount(p,minlength=24).min()>0:return p
 raise ValueError('Empty receiver')
@torch.no_grad()
def primary(d,sd):
 sz=os.environ['CSIZE'];filename=SRC/f'task30_{sz}_{TASK}_{sd}.npz'
 fp=OUT/f'sharedtest_{sz}_{TASK}_{sd}.npz'
 if fp.with_suffix('.json').exists():
  assert pdigest(fp)==json.loads(fp.with_suffix('.json').read_text())['sha'];return
 info=json.loads(filename.with_suffix('.json').read_text())
 assert info['sha']==pdigest(filename) and info['model']==sz and info['task']==TASK and info['seed']==sd
 assert info['radio']==pdigest(ROOT/'cell/radio.npz')
 for key,name in [('bank',f'intent_a_{sd}.npz'),('filt',f'sens_intent_{sd}.npz'),('intent','intent.npz')]:
  assert info[key]==pdigest(O/name),(key,sd)
 t0=time.perf_counter();raw=b.load(filename)
 bank=taskbank(sd)
 sample=Dataset(d,bank)
 assert all(np.array_equal(v,raw[k])for k,v in [('identity',sample.idx),('y',sample.y),('who',sample.who)])
 other=Down(bank)
 assert other.transcript.hexdigest()==info['other']
 t1=time.perf_counter();profiles=info['profiles'];assert profiles==[1,4,7,10,13,16]
 predictions=[];losses=[];matches=0;counts=[];witness=[]
 for p in profiles:
  before=time.perf_counter()
  values,errors=recompute(bank,raw,p,other,None)
  assert len(values)==10
  cache={};rows=[];sig=[]
  for j,B in enumerate(values):
   B=np.ascontiguousarray(B,dtype='f4');current=[];keylist=[]
   for i,bmat in enumerate(B):
    key=hashlib.sha256(bmat.tobytes()).hexdigest()
    if key not in cache:
     # Repeat the receiver's right factor for every shard. This preserves
     # the primary GPU batch shape and the masked token sequence indexing.
     v=sample.predict(np.broadcast_to(bmat,(24,*bmat.shape)).copy())
     cache[key]=v.astype('u1')
    keylist.append(key);current.append(cache[key])
   check=np.asarray(current,dtype='u1')
   true=check[sample.who,np.arange(len(sample.who))]
   mismatches=np.sum(true!=raw[f'p{p}'][j])
   assert not mismatches,(sz,TASK,sd,p,j,int(mismatches))
   matches+=len(true);sig.append(keylist)
   rows.append(check)
  predictions.append(rows);losses.append(errors);counts.append(len(cache));witness.append(sig)
  print('SHARED',sz,TASK,sd,p,len(cache),matches,round(time.perf_counter()-before,3),flush=True)
 fresh=draw(sample.y,sd)
 temp=fp.with_suffix('.stage')
 with temp.open('wb')as fw:
  np.savez_compressed(fw,pred=np.asarray(predictions,dtype='u1'),label=sample.y,original=sample.who,skew=fresh,
     methods=np.array(order),factors=np.array(witness,dtype='S64'),error=np.array(losses),profile=profiles)
 temp.replace(fp)
 meta=dict(sha=pdigest(fp),plan=rk.dig(rk.plan),protocol=rk.dig(rk.S/'review_shared_plan.json'),entry=pdigest(Path(__file__)),
           tested=matches,scored=matches*24,unique_counts=counts,source=pdigest(filename),model=sz,task=TASK,seed=sd,
           setup=t1-t0,seconds=time.perf_counter()-t0,peak=torch.cuda.max_memory_allocated(),
           rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,torch=str(torch.__version__),cuda=torch.version.cuda)
 temp.write_text(json.dumps(meta,sort_keys=True));temp.replace(fp.with_suffix('.json'))
 print('DIRECT_TEST',sz,TASK,sd,meta['scored'],round(meta['seconds'],2),flush=True)
if __name__=='__main__':
 d=Last(float(os.getenv('FRACTION','.25')))
 for sd in ([62001]if 'one'in sys.argv else NS):
  primary(d,sd)
 print('END_SHARED',TASK,flush=True)
