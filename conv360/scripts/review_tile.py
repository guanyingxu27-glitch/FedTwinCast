"""Check whether arithmetic batching changes any coefficient or decision. Does not select a new model."""
from review_kernel import *
import review_kernel as krn
import reference,dataclasses
from types import SimpleNamespace
from quadratic import Gains
original=krn.dense_coeff
def batched(rec,pred,C,w,ix,r,L,D,inv,pr,step):
 # Every packed bound and correction is computed per distinct history. Slice only that axis.
 out=[]
 for j in range(0,len(ix),step):
  sl=slice(j,j+step)
  out.append(original(rec,pred,C,w,ix[sl],r[sl],L,D,inv[sl],SimpleNamespace(x=pr.x[sl])))
 return (Gains(*(np.concatenate([getattr(z[0],k)for z in out])for k in ['a','b','c'])),
           *(np.concatenate([z[k]for z in out])for k in range(1,4)))
def check_sizes(*args):
 gc.collect()
 for k in [0,4,8,12,16,24,0]:
  s=clock()
  x=batched(*args,step=k)if k else original(*args)
  stamp=(clock()-s)/1e6
  if not k:ref=x
  left=[x[0].a,x[0].b,x[0].c,*x[1:]]
  right=[ref[0].a,ref[0].b,ref[0].c,*ref[1:]]
  assert all(np.array_equal(a,b)for a,b in zip(left,right))
  print('TILE',len(args[4]),k,round(stamp,2),'identical',flush=True)
 return ref
if __name__=='__main__':
 os.sched_setaffinity(0,{sorted(os.sched_getaffinity(0))[-1]})
 krn.dense_coeff=check_sizes
 case(os.environ['CSIZE'],96,14,1,'steady')
