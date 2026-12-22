"""Development probes of fixed Qwen readouts. No test row or label is used.
These are diagnostics on the cloud. The pooled fit is never used to initialize, 
score or make updates in a federated model. Its data access is stated explicitly.
"""
from train import *
from tokenizers import Tokenizer
WDEV=C/'analysis'/'devprobe'
def end_tokens():
 tokens=Tokenizer.from_file(str(R/'model'/'tokenizer.json')).encode('\nIntent:',add_special_tokens=False).ids
 return tokens
@torch.no_grad()
def features(d,seed,roles=(0,1,2)):
 bank,A,B,head,_=prep(d,seed)
 out={};ts=end_tokens()
 data=last_block.load(last_block.O/'intent.npz')
 for role in roles:
  ids=np.flatnonzero(d.meta[:,1]==role)
  chunks=[]
  for lo in range(0,len(ids),96):
   ix=ids[lo:lo+96]
   c=d.context(ix);p=c['pos']
   u=p+1-len(ts)
   assert torch.all(u>0)
   ref=take(u)[:,None]+np.arange(len(ts))
   assert (data['X'][ix[:,None],ref]==ts).all()
   h=torch.as_tensor(np.array(d.h[ix]),device='cuda',dtype=torch.float32)
   rh=F.normalize(h,dim=-1)
   avg=(rh*(torch.arange(32,device='cuda')[None,:]<u[:,None]).unsqueeze(-1)).sum(1)/u[:,None]
   raw=d.raw(c,A,B)
   chunks.append(dict(word=avg,last=h[torch.arange(len(u),device='cuda'),u-1],prompt=c['res'],final=raw,
                base=d.raw(c,A,torch.zeros_like(B)),orig=(raw-head['mean'])*head['inv']@head['w']+head['b']))
  out[role]={k:torch.cat([q[k] for q in chunks]) for k in chunks[0]}
  out[role]['y']=torch.as_tensor(d.meta[ids,3],device='cuda',dtype=torch.long)
 return out
def normal(t,mu,s):
 return F.normalize((t-mu)/s,dim=-1)
def probe():
 torch.manual_seed(62001)
 d=Last(.061);steps=features(d,62001)
 K=steps[0]['orig'].shape[-1]
 report=[]
 def acc(y,z):
  return [float((y==z.argmax(-1)).float().mean()*100.),float(F.cross_entropy(z,y))]
 yv=steps[2]['y']
 print('BASE',SZ,TASK,acc(yv,steps[2]['orig']),flush=True)
 for pool,use in [('init',[0]),('pooled_diagnostic',[0,1]),('federated_rows_diagnostic',[1])]:
  y=torch.cat([steps[r]['y'] for r in use])
  label=F.one_hot(y,K).float()
  avg=label.mean(0,keepdim=True)
  preds={}
  for name in ['word','last','prompt','final','base']:
   ref=torch.cat([steps[r][name] for r in use])
   v=steps[2][name]
   mu=ref.mean(0);sd=ref.std(0).clamp_min(.08*ref.std(0).median().item())
   a=normal(ref,mu,sd);z=normal(v,mu,sd)
   x=(a.T@a);t=a.T@(label-avg)
   for reg in [.25,1.,4.,16.]:
    g=torch.linalg.cholesky(x+reg*torch.eye(len(x),device='cuda'))
    o=z@torch.cholesky_solve(t,g)+avg
    scale=8./o.amax(1).mean()
    preds[name,reg]=o*scale
  for reg in [.25,1.,4.,16.]:
   preds['mix',reg]=sum(preds[m,reg] for m in ['word','prompt','final'])/3
   preds['mixsrc',reg]=preds['mix',reg]*.75+steps[2]['orig']*.25
  rows={f'{k}-{r}':acc(yv,v) for (k,r),v in preds.items()}
  report.append([pool,rows])
  print('PROBE',SZ,TASK,pool,{name:round(max(acc(yv,v)[0] for (k,r),v in preds.items() if k==name),3) for name in ['word','last','prompt','final','base','mix','mixsrc']},flush=True)
 f=WDEV/(SZ+'_'+TASK+'.json')
 stamp(f,dict(task=TASK,model=SZ,dev_only=True,seed=62001,code=sha(Path(__file__)),calibration=acc(yv,steps[2]['orig']),scores=report))
 print('END_PROBE',SZ,TASK,torch.cuda.max_memory_reserved()//2**20,flush=True)
if __name__=='__main__':probe()
