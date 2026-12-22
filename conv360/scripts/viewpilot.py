"""Matched QKV or Q adaptation, full-duration development-only pilot.
Rows t=336:6:360 on validation, no access to held outputs. The only trained
quantity is still the right factor. Complete delivery first to isolate training.
"""
from mview import *
DROOT=C/'analysis'/'probe_fit'/SZ/TASK
def score_pair(d,c,A,B,head,cache,ids):
 assert B.ndim in (2,3)
 part=d.logits(c,c['x']@A,B,head)
 phi=cache['phi'][ids];code=cache['queries']@A
 if B.ndim==3:
  res=torch.bmm(phi.view(len(B),-1,2048),B.transpose(1,2)).reshape(-1,32)@code.T
 else:res=(phi@B.T)@code.T
 return part,res-cache['prior'][ids]
def train(d,cfg,obj,seed,trial):
 bank,A,B,head,(_,active,batches)=cfg
 dst=DROOT/str(seed)/(trial+'.json')
 if dst.is_file():
  assert json.loads(dst.read_text())['src']==sha(Path(__file__))
  return
 tic=time.perf_counter()
 name,k1,k2,step,ls=obj
 valids=np.flatnonzero(d.meta[:,1]==2)
 y=take(torch.as_tensor(d.meta[valids,3],device='cuda',dtype=torch.long))
 cache=read(seed)
 server=Server(B,step)
 @torch.no_grad()
 def quality(X):
  parts=[];delta=[]
  for lo in range(0,len(valids),256):
   idx=valids[lo:lo+256];c=d.context(idx)
   p,other=score_pair(d,c,A,X,head,cache,idx)
   parts.append(p)
   delta.append(other)
  q=torch.cat(parts);m=torch.cat(delta)
  results=[]
  for w in [0.,.15,.33,.5,.67,1.]:
   raw=w*q+(1.-w)*cache['fused'][valids]
   h=raw+k2*m
   results.append([w,*confusion(y,take(h.argmax(1)),q.shape[1]),float(F.cross_entropy(h,torch.as_tensor(y,device='cuda')))])
  return results
 X=B;v=[]
 for t,idxs in enumerate(batches,1):
  server.opt.param_groups[0]['lr']=step*sched(t,'decay')
  U=X.repeat(8,1,1)
  for unit in idxs:
   idx=unit.flatten()
   c=d.context(idx)
   U=U.detach().requires_grad_()
   z,aux=score_pair(d,c,A,U,head,cache,idx)
   g=k1*z+(1.-k1)*cache['fused'][idx]+k2*aux
   loss=F.cross_entropy(g,c['y'],reduction='none',label_smoothing=ls).view(8,-1).mean(1)
   grad,=torch.autograd.grad(loss.sum(),U)
   U=U.detach()-.04*grad/torch.linalg.vector_norm(grad,dim=(1,2),keepdim=True).clamp_min(1.)
  X=server.push((X[None]-U)/.08)
  if t in (24,120,240,336,342,348,354,360):v.append([t,quality(X)])
 val=np.mean([o[1] for o in v[-5:]],axis=0)
 source=sha(Path(__file__))
 stamp(dst,dict(task=TASK,model=SZ,trial=trial,settings=obj,seed=seed,src=source,roster=hashfields(*cfg[-1]),ticks=v,checksum=hasher(take(X)),
           view=json.loads(cmeta(seed).read_text())['shared'],protocol="validation-only, full right-factor training",seconds=time.perf_counter()-tic))
 print('FIT',SZ,TASK,seed,trial,step,np.round(val[:,1]*100.,2),round(time.perf_counter()-tic,1),torch.cuda.max_memory_reserved()//2**20,flush=True)
def list_configs():
 return dict(
  s0=['qkv',1.,0.,.004,0.],
  sf=['qkv_fused_train',.33,0.,.012,0.],
  sl=['qkv_fused_label',.33,0.,.012,.05],
  t0=['tie',.33,4.,.004,0.],
  t1=['tie',.33,16.,.004,0.],
  t2=['tie',.33,16.,.012,0.],
  t3=['tie',.33,4.,.012,0.],
  t4=['tie',.33,16.,.004,.05],
  t5=['tie',.33,64.,.001,0.],
  t6=['tie',.33,64.,.004,0.],
  t7=['tie',.33,4.,.032,0.],
  t8=['tie',.33,4.,.004,.05])
if __name__=='__main__':
 d=Last(.055);seed=int(sys.argv[1])
 cfg=prep_long(d,seed,360)
 for trial in sys.argv[2:]:
  train(d,cfg,list_configs()[trial],seed,trial)
 print('END_PILOT',SZ,TASK,flush=True)
