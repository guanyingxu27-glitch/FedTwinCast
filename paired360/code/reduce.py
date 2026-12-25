if not __debug__:raise SystemExit('Run with assertions enabled')
import numpy as np,json,hashlib,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
raw=root/'evidence';out=root/'work'
out.mkdir(exist_ok=True)
spec=json.loads((root/'code/protocol.json').read_bytes())
seals=root/'sealed'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def sig(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def tally(a,b,m):
 idx=np.broadcast_to(np.arange(a.shape[0])[:,None]*m,a.shape)+b
 return np.bincount(idx.ravel(),weights=a.ravel(),minlength=len(a)*m).reshape(len(a),m)
def classes(pred,y,who):
 y=y.astype('i4');nc=int(y.max())+1;owner=who.astype('i4')
 assert pred.shape==(360,4,len(y))and pred.max()<nc and 24==owner.max()+1
 pred=pred.reshape(-1,len(y));correct=pred==y

 grp=owner*nc;support=np.bincount(grp+y,minlength=24*nc).reshape(24,nc)
 width=(support>0).sum(1)
 assert np.min(width)>0
 C=[];F=[]
 for start in range(0,len(pred),72):
  p=pred[start:start+72].astype('i4');yes=correct[start:start+72]
  ix=np.arange(len(p))[:,None]*24*nc+grp
  got=np.bincount((ix+p).ravel(),minlength=len(p)*24*nc).reshape(-1,24,nc)
  tp=np.bincount((ix+y)[yes],minlength=len(p)*24*nc).reshape(-1,24,nc)
  both=got+support
  C.append((2*tp/np.maximum(1,both)).sum(2)/width)
  F.append((2*tp.sum(1)/np.maximum(1,both.sum(1)))[:,support.sum(0)>0].mean(1))
 return np.vstack(C).reshape(360,4,24),np.concatenate(F).reshape(360,4)
def process(p):
 info=json.loads(p.with_suffix('.json').read_bytes())
 size,task=p.parts[-3:-1];sd=info['seed'];i=info['panel']
 assert info['size']==size and info['task']==task and p.name==f's{sd}_p{i:02d}.npz'
 assert info['sha']==digest(p) and info['plan']==digest(root/'code/protocol.json') and info['code']==digest(root/'code/paired.py')
 path=out/f'{size}_{task}_{sd}_{i:02d}.npz'
 if path.exists():
  with np.load(path)as v:
   if v['source']==info['sha']and v['code']==digest(Path(__file__)):return
 with np.load(p,allow_pickle=False)as data:
  pred=data['pred'];y=data['y'];who=data['who'];loss=data['loss'];ce=data['ce'];eq=data['eq']
  assert np.isfinite(loss).all() and np.isfinite(ce).all() and ce.min()>=0
  assert np.max(loss[:,2]-loss[:,0])<=0 and np.max(loss[:,3]-loss[:,0]+data['lower'])<1e-8
  assert np.array_equal(loss[:13,:3],np.repeat(loss[:13,:1],3,axis=1))
  assert np.all(pred[:13,:3]==pred[:13,:1])
 with np.load(seals/(size+'_actions.npz'))as v:
  expect=list(map(lambda a:a.tobytes().hex(),v[f'{task}_{sd}_{i:02d}_hash']))
 assert info['source']==expect[0] and sig(y)==expect[7] and sig(loss[:,:3])==expect[9]
 ticks=np.array([j for j in range(1,361) if j==1 or(j<=24 and j%3==0)or j%6==0])
 assert sig(pred[ticks-1][:,[0,2]])==expect[10]and sig(pred[-1,:3])==expect[11]
 n=len(y);w=np.bincount(who,minlength=24)
 assert w.sum()==n and w.max()-w.min()<=1
 cf,F=classes(pred,y,who)
 truth=pred==y
 def count(mask):
  return tally(mask.reshape(-1,n),who,24).reshape(*mask.shape[:-1],24).astype('i2')
 hits=count(truth)
 adds=count(truth&~truth[:,2:3])
 fixes=count(~truth&truth[:,2:3])
 flips=count(pred!=pred[:,2:3])
 harm0=count(truth[:,:1]&~truth)
 repair0=count(~truth[:,:1]&truth)
 assert np.array_equal(fixes-adds,hits[:,2:3]-hits)and np.array_equal(repair0-harm0,hits-hits[:,:1])
 assert (fixes+adds<=flips).all()
 assert np.all((~eq)|(flips[:,[1,3]]==0))
 ord=np.argsort(hits/w,axis=-1)
 tail=np.take_along_axis(hits/w,ord[:,:,:3],axis=-1)@np.array([1,1,.4])/2.4

 acc=hits[:,0]/w;low=np.sort(acc,axis=1)[:,2:3]
 mask=(acc<low).astype('f8');equal=acc==low;mass=(2.4-mask.sum(1))/equal.sum(1)
 weight=(mask+mass[:,None]*equal)/2.4
 assert np.allclose(weight.sum(1),1)
 tail0=np.einsum('tac,tc->ta',hits/w,weight)
 assert np.allclose(tail[:,0],tail0[:,0])
 with path.with_suffix('.tmp').open('wb')as f:
  np.savez_compressed(f,hits=hits,n=w.astype('i2'),f1=cf,macro=F,tail=tail,tail0=tail0,fix=fixes,add=adds,
       changed=flips,damaged=harm0,corrected=repair0,source=info['sha'],code=digest(Path(__file__)))
 path.with_suffix('.tmp').replace(path)
if __name__=='__main__':
 sample=sorted(p for p in (raw/'results').glob('*/*/*.npz') if p.with_suffix('.json').exists())
 for j,p in enumerate(sample):
  process(p)
  if j%60==59:print('Verified',j+1,flush=True)
 print('Complete paths',len(sample),flush=True)
