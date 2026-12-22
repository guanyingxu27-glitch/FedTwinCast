"""Optional shared, source-calibrated multiview readout, implemented for ALL FL controls.
All learned statistics come only from the source set. No validation/test normalization.
Uses existing Qwen last attention adapter for class-conditioned residuals. No new 
trainable weights. Development and locked test features are physically separated.
"""
from devprobe import features, normal
from train import *
from collections import OrderedDict
RAM=Path('/dev/shm/ftc-source-r1')
VIEWS=['word','prompt','final']
def cpath(seed,held=False):
 return RAM/SZ/TASK/('held' if held else 'dev')/(str(seed)+'.pt')
def cmeta(seed,held=False):
 return C/'analysis'/'readout'/SZ/TASK/(str(seed)+('_held' if held else '')+'.json')
def norm(z):
 return F.normalize(z,dim=-1)
def ridge(X,Y):
 reg=1.
 prod=X.T@X
 L=torch.linalg.cholesky(prod+reg*torch.eye(len(prod),device='cuda'))
 Z=torch.cholesky_solve(X.T,L)
 U=Z@Y
 # Calibration-only leave-one-out predictions for scale. No dev or test averaging.
 hat=(Z.T*X).sum(1,keepdim=True)
 loo=(X@U-Y*hat)/(1.-hat).clamp_min(.001)
 st=loo.max(1).values.mean().clamp_min(.01)
 return U,st
def basis(src,k):
 # Standardized class centroids define row codes, in the dominant 32
 # eigen-directions of their Gram matrix. Fix component signs.
 import scipy.linalg
 gram=take(src.double()@src.double().T)
 val,Q=scipy.linalg.eigh(gram)
 vec=Q[:,-32:][:,::-1].copy()
 vec*=np.where(vec[np.abs(vec).argmax(0),np.arange(32)]<0.,-1.,1.)
 assert len(val)==k and val[-32]>0
 return norm(gpu32(vec))
def read(seed,held=False):
 p=cpath(seed,held)
 a=json.loads(cmeta(seed,held).read_text())
 assert a['source']==sha(Path(__file__)) and a['seed']==seed and a['held']==held
 assert a['file']==sha(p)
 return torch.load(p,map_location='cuda',weights_only=True)
def ensure(seed,held=False):
 p=cpath(seed,held)
 if not p.exists():
  make(seed,held)
 return read(seed,held)
def vhash(z):
 return hashfields(*(take(v) for v in z.values()))
def fixed(code,A):
 # The same fixed class queries are passed through the effective adapter
 # in all algorithms. This is a right inverse, not a client-specific fit.
 H=A.double()
 z=(code.double()@torch.linalg.solve(H.T@H,H.T)).float()
 assert float((z@A-code).abs().max())<3.e-6
 return z
def checklock():
 p=C/'analysis'/'triallock'/SZ/(TASK+'.json')
 assert p.is_file() and json.loads(p.read_text())['scope']=='held'
 return sha(p)
@torch.no_grad()
def make(seed,held=False):
 t0=time.perf_counter()
 if held:checklock()
 d=Last(.069)
 roles=[0,3] if held else [0,1,2]
 src=features(d,seed,roles)
 x=src[0];Y=F.one_hot(x['y'],x['orig'].shape[1]).float()
 num=Y.sum(0)
 assert (num>0).all()
 avg=Y.mean(0,keepdim=True)
 shared=OrderedDict(prior=avg)
 readouts={};vecs={}
 for v in VIEWS:
  ref=x[v]
  mu=ref.mean(0);sd=ref.std(0).clamp_min(.08*ref.std(0).median().item())
  U,scale=ridge(normal(ref,mu,sd),Y-avg)
  shared[v+'_mu']=mu;shared[v+'_sd']=sd;shared[v+'_u']=U;shared[v+'_scale']=scale
  readouts[v]={};vecs[v]={}
  for r in roles:
   y=normal(src[r][v],mu,sd)
   readouts[v][r]=8.*(y@U+avg)/scale
   vecs[v][r]=y
 # A unit-length pooled descriptor for the tied linear residual. Right padding
 # affects only this auxiliary readout. All original QKV columns still adapt.
 phi={r:norm(sum(vecs[v][r] for v in VIEWS)) for r in roles}
 assert all(2048>=y.size(1) for y in phi.values())
 codes=basis(norm(((Y-avg).T@phi[0])/num[:,None]),len(num))
 _,A,B,head,_=prep(d,seed)
 queries=fixed(codes,A)
 shared['code']=codes
 entries=OrderedDict()
 for r in roles:
  inds=torch.as_tensor(np.flatnonzero(d.meta[:,1]==r),device='cuda')
  pts=F.pad(phi[r],(0,2048-phi[r].size(1)))
  initial=src[r]['orig']
  fused=sum(readouts[v][r] for v in VIEWS)/len(VIEWS)
  prior=(pts@B.T)@(queries@A).T
  for name,value in dict(phi=pts,orig=initial,fused=fused,prior=prior).items():
   if name not in entries:entries[name]=value.new_zeros((len(d.meta),value.size(1)))
   entries[name][inds]=value
 entries['queries']=queries;entries['code']=codes
 fields=dict(held=held,source=sha(Path(__file__)),role=roles,seed=seed,size=SZ,task=TASK,shared=vhash(shared),
             source_sha=hashfields(d.meta[d.meta[:,1]==0]),counts=[len(src[r]['y']) for r in roles],feature=vhash(entries),
             objects={k:list(v.shape) for k,v in shared.items()},bytes=sum(u.numel()*u.element_size() for u in shared.values()))
 if held:
  fields['lock']=checklock()
  old=json.loads(cmeta(seed,False).read_text())
  assert old['shared']==fields['shared']
 else:
  fields['v0']=[]
  for w in [0.,.15,.33,.5,.67,1.]:
   scores=entries['fused'][d.meta[:,1]==2]*(1.-w)+w*src[2]['orig']
   fields['v0'].append([w,*confusion(take(src[2]['y']),take(scores.argmax(1)),len(num)),float(F.cross_entropy(scores,src[2]['y']))])
 dst=cpath(seed,held)
 dst.parent.mkdir(parents=True,exist_ok=True)
 tmp=dst.with_suffix('.part')
 torch.save({k:r.cpu() for k,r in entries.items()},tmp)
 tmp.replace(dst)
 fields['file']=sha(dst)
 manifest=cmeta(seed,held)
 if manifest.exists():
  before=json.loads(manifest.read_text())
  assert all(fields[k]==before[k] for k in ['shared','feature','held','source','seed','bytes'])
 stamp(manifest,fields)
 print('VIEW',SZ,TASK,seed,'test' if held else np.round(np.array(fields['v0'])[:,1],4),'MB',torch.cuda.max_memory_reserved()//2**20,'s',round(time.perf_counter()-t0,1),flush=True)
if __name__=='__main__':
 assert sys.argv[1] in ('dev','held')
 for seed in map(int,sys.argv[2:]):
  assert seed in SEEDS
  if not cpath(seed,sys.argv[1]=='held').exists():make(seed,sys.argv[1]=='held')
  else:read(seed,sys.argv[1]=='held')
 print('END_VIEWS',SZ,TASK,flush=True)
