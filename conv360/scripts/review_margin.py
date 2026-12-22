"""Score margins on archived evaluation requests; never accessible to the selector."""
from review_shared import *
def loss(x,y):
 z=x-x.max(axis=1)[:,None]
 return np.log(np.exp(z).sum(axis=1))-z[np.arange(len(y)),y]
@torch.no_grad()
def audit(d,sd):
 sz=os.environ['CSIZE'];filename=SRC/f'task30_{sz}_{TASK}_{sd}.npz'
 fp=OUT/f'margins_{sz}_{TASK}_{sd}.npz'
 if fp.with_suffix('.json').exists():
  assert pdigest(fp)==json.loads(fp.with_suffix('.json').read_text())['sha'];return
 meta=json.loads(filename.with_suffix('.json').read_text())
 assert meta['sha']==pdigest(filename)and meta['radio']==pdigest(ROOT/'cell/radio.npz')
 for key,name in [('bank',f'intent_a_{sd}.npz'),('filt',f'sens_intent_{sd}.npz'),('intent','intent.npz')]:
  assert pdigest(O/name)==meta[key]
 raw=b.load(filename);st=time.perf_counter()
 bank=taskbank(sd)
 sample=Dataset(d,bank);other=Down(bank)
 assert other.transcript.hexdigest()==meta['other']
 assert all(np.array_equal(v,raw[k])for k,v in [('identity',sample.idx),('y',sample.y),('who',sample.who)])
 y=sample.y;sets=[];cases=0;sw=[]
 for p in meta['profiles']:
  Bmat,E=recompute(bank,raw,p,other,None)
  ids=np.arange(len(y))
  logits=[]
  for j,B_i in enumerate(Bmat):
   B_i=np.ascontiguousarray(B_i,dtype='f4')
   z=d.logits(sample.ctx,sample.z,gpu(B_i,torch.float32),sample.head)[sample.gindex]
   v=z.cpu().numpy().astype('f8')
   assert np.isfinite(v).all() and np.array_equal(v.argmax(1),raw[f'p{p}'][j])
   cases+=len(y)
   logits.append(v)
  u=logits[0];gap=np.sort(u,axis=1)
  gap=gap[:,-1]-gap[:,-2]
  bottom=np.zeros(len(y),dtype='u1')
  bottom[np.argsort(gap,kind='stable')[:(len(y)+9)//10]]=1
  ce0=loss(u,y);pred=u.argmax(1)
  values=[];mis=0
  for j,v in enumerate(logits):
   delta=v-u
   width=delta.max(axis=1)-delta.min(axis=1)
   moved=pred!=v.argmax(1)
   mis+=np.count_nonzero((gap>width)&moved)
   values.append(np.stack((width,loss(v,y)-ce0)))
  assert mis==0
  sw.append(np.stack(values))
  sets.append(np.stack([gap,ce0,bottom]))
 temp=fp.with_suffix('.stage')
 with temp.open('wb')as f:
  np.savez_compressed(f,settings=meta['profiles'],methods=np.asarray(order),D=np.asarray(sw),reference=np.asarray(sets))
 temp.replace(fp)
 doc=dict(sha=pdigest(fp),plan=rk.dig(rk.plan),protocol=rk.dig(rk.S/'review_margin_plan.json'),source=meta['sha'],
    entry=pdigest(Path(__file__)),reuse=rk.dig(rk.S/'review_shared.py'),size=sz,task=TASK,seed=sd,
    tested=cases,seconds=time.perf_counter()-st,peak=torch.cuda.max_memory_allocated())
 temp.write_text(json.dumps(doc,sort_keys=True));temp.replace(fp.with_suffix('.json'))
 print('MARGIN',sz,TASK,sd,cases,round(doc['seconds'],2),flush=True)
if __name__=='__main__':
 d=Last(float(os.getenv('FRACTION','.10')))
 for sd in NS:audit(d,sd)
 print('CHECKED_MARGIN',TASK,flush=True)
