"""Same six measured records, five deadlines. Only v24 work copies affect v24 inference.
All 23 previous persistent positions use the original update in reception order.
The current packet mask is held out until the broadcast choices are fixed.
"""
from inference import *
import review_sync as audit
from review_window_data import write,present,opt,spec
import time,sys,gc,os
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
recipe=audit.OUT/'window_recipe.npz'
if not recipe.is_file():recipe=Path('/dev/shm/ftc-verify-input/window_recipe.npz')
recipe_info=present(recipe)
assert recipe_info and recipe_info['radio']==pdigest(ROOT/'cell/radio.npz')
protocol=pdigest(Path(__file__))
def score(d,sd,r):
 model=os.environ['CSIZE']
 fp=audit.OUT/f'window_{model}_{TASK}_{sd}.npz'
 if present(fp):
  assert present(fp)['entry']==protocol
  return
 assert sd in opt['seeds'] and TASK in opt['tasks']and model in opt['models']
 assert RULES+['local_projection']==opt['methods']
 tic=time.perf_counter()
 bank=taskbank(sd);w=bank.weight
 sample=Dataset(d,bank,3)
 rank=[];original=[];active=[];dat=[];details=[];joint=[];usage=[];work=[];counts=[];S=[]
 raw0=Path('/dev/shm/ftc-verify-input')/f'task30_{model}_{TASK}_{sd}.npz'
 meta=json.loads(raw0.with_suffix('.json').read_text())
 assert meta['model']==model and meta['task']==TASK and meta['seed']==sd and pdigest(raw0)==meta['sha'] and pdigest(O/'intent.npz')==meta['intent']
 assert meta['bank']==pdigest(O/f'intent_a_{sd}.npz') and meta['filt']==pdigest(O/f'sens_intent_{sd}.npz')
 check=b.load(raw0)
 assert np.array_equal(check['who'],sample.who)and np.array_equal(check['y'],sample.y)and np.array_equal(check['identity'],sample.idx)
 C=bank.C[24]
 for z,(link,ms,prior) in enumerate(zip(r['link'],r['ms'],r['prior'])):
  hashwire=hashlib.sha256()
  plans=orig(bank,prior)
  packets=[];st=b.initial(24,bank)
  history=r['mask'][z,:,:23]
  for step,base in enumerate(plans,1):
   frames=b.encode(base,step)
   assert sum(len(v)+28 for v in frames)==8432
   raw=Packet.parse(frames,step)
   msg=b''.join(frames);hashwire.update(msg)
   if ms==30:assert msg==check[f'w{3*link+1}'][step-1].tobytes()
   if step==24:break
   st=raw.forward(st,history[:,step-1]);packets.append(raw)
  assert step==24 and len(packets)==23
  replay=reverse(packets,history,raw,C)
  dec=Decision(base,raw,replay,C,w,st[0]+RHO*st[1],None)
  opts=[serial(base,24,frames,dec,j) for j in range(5)]
  groups,codes=local_bytes(frames,C,24)
  # Defer reading the actual mask until the candidate decision and serialization are complete.
  mask=r['mask'][z,:,23]
  saved=raw.forward(st,mask)
  values=[];offers=[]
  for j in range(5):
   blob=b''.join(opts[j][2]);old,new=raw_alt(np.frombuffer(blob,dtype='u1'),24)
   assert all(np.array_equal(y,x)for y,x in zip(saved,old.forward(st,mask)))
   values.append(new.forward(st,mask)[0])
   offers.append(hashlib.sha256(blob).hexdigest())
   if ms==30:assert blob==check[f'u{3*link+1}'][j].tobytes()
  assert np.array_equal(values[0],saved[0])
  local,nproj,nlocal=paired_work(saved[0],groups,codes,mask,bank,C)
  values.append(local)
  stress=np.asarray([wb(y-C,w) for y in values])
  assert np.isfinite(stress).all()and (stress[[4,5]]<=stress[0]).all()
  ys=[];stat=[];valid=[]
  for idx,y in enumerate(values):
   result,eff=sample.score(y,24)
   assert np.array_equal(eff[:,0],stress[idx])
   ys.append(result);stat.append(eff)
   valid.append(np.any(y!=values[0],axis=(1,2,3)))
  if ms==30:assert np.array_equal(np.asarray(ys),check[f'p{3*link+1}'][:6])
  chosen=np.zeros((5,12),'i4')
  for j,o in enumerate(opts):chosen[j,dec.labels]=o[3]
  joint.append(chosen)
  dat.append(ys);details.append(stat)
  rank.append(st[2]);active.append(valid)
  original.append(hashwire.hexdigest());work.append(offers);usage.append([nproj,nlocal])
  S.append(len(dec.labels));counts.append([len(np.unique(history.reshape(24,-1),axis=0)),int(mask.sum()),int((mask.sum(-1)>0).sum())])
  if z%5==4:print('WINDOW',model,TASK,sd,link,round(time.perf_counter()-tic,1),flush=True)
 meta0=dict(entry=protocol,radio=recipe_info['radio'],source=meta['sha'],model=model,task=TASK,seed=sd,recipe=recipe_info['sha'],
            seconds=time.perf_counter()-tic,device=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated())
 write(fp,meta0,pred=np.array(dat,dtype='u1'),detail=details,groups=rank,changed=active,usage=usage,code=joint,count=counts,classes=S,
       y=sample.y,who=sample.who,idx=sample.idx,wire0=np.asarray(original,dtype='S64'),wire=np.asarray(work,dtype='S64'),
       link=r['link'],ms=r['ms'],method=opt['methods'])
 print('WINDOW_SEALED',model,TASK,sd,round(meta0['seconds'],2),flush=True)
if __name__=='__main__':
 radio=b.load(recipe)
 obj=Last(float(os.environ.get('FRACTION','.08')))
 for n in (list(map(int,sys.argv[1:]))or NS):
  score(obj,n,radio)
  gc.collect();torch.cuda.empty_cache()
 print('WINDOW_END',TASK,flush=True)
