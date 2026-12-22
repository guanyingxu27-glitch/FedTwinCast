"""Cache a rigorous bound on the mask coefficients once per frame, group and state.
Fall through to original directed high-precision evaluation whenever an interval touches both sides.
"""
import os,ctypes as ct
from pathlib import Path
import numpy as np
import rules,reference
from collections import Counter
stats=Counter()
orig=reference.narrowed
lib=ct.CDLL(str(Path(__file__).resolve().parent.parent/'aux/libinterval.so'))
assert lib.itest()==1
def proto(f,types):
 f.argtypes=types;f.restype=ct.c_int;return f
ip=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
dp=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
compute=proto(lib.fillbounds,[ip,ip]+[dp]*10)
dot=proto(lib.dotbounds,[dp,ct.c_int,ct.c_int,dp])
shared={}
recent=None
def interval(rec,forecast,C,w,rows,L,D,r,mask,choice,precision):
 global recent
 k=(int(r),int(rows))
 assert 0<=mask<=1023 and 0<=choice<=1023
 if recent is not rec:
  shared.clear();recent=rec
 if k not in shared:
  ints=[np.ascontiguousarray(a,dtype='i4') for a in (rec.block,rec.pos)]
  doubles=[np.ascontiguousarray(a,dtype='f8') for a in (rec.Q,rec.A,rec.l[r],rec.d[r],L,D,forecast,C,w)]
  assert [a.size for a in ints]==[41,41] and ints[0].min()>=0 and ints[1].min()>=0 and ints[0].max()<8 and ints[1].max()<10
  assert [a.size for a in doubles]==[41*32,41*256,41,41,41,41,65536,65536,8]
  assert all(np.isfinite(buf).all() for buf in doubles)
  bounds=np.empty((210,2))
  code=compute(*ints,*doubles,bounds)
  if code!=0:raise ArithmeticError(('enclosure status',code))
  assert np.isfinite(bounds).all() and (bounds[:,0]<=bounds[:,1]).all()
  shared[k]=(bounds,doubles);stats['fills']+=1
 coeff,store=shared[k]
 # Each receiver ID fixes the state within a release. Verify that the same input arrays are used.
 for disk,arr in zip(store[4:],(L,D,forecast,C,w)):
  if disk.ctypes.data!=arr.ctypes.data:assert np.array_equal(disk,arr)
 out=np.empty(2)
 if dot(coeff,int(mask),int(choice),out)!=0:raise ArithmeticError
 return tuple(map(float,out))
def fast(*args):
 stats['queries']+=1
 lo,hi=interval(*args)
 if lo>=0. or hi<0.:
  stats['certified']+=1
  return lo,hi
 stats['mpfr']+=1
 return orig(*args)
def install():
 if rules.narrowed is fast:return
 assert rules.narrowed==orig
 rules.narrowed=fast
 print('INTERVAL',str(Path(__file__).name),flush=True)
