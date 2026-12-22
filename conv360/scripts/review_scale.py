"""Supplemental receiver timing. Primary reference runs in a fresh process per N and model.
Check row-tiling of the direct numerical guard without changing the candidate search or certification.
"""
from review_kernel import *
import review_kernel as kr
from review_tile import batched,original
from collections import defaultdict
from functools import partial
def identical(a,b):
 assert all(np.array_equal(x,y)for x,y in zip([a[0].a,a[0].b,a[0].c,*a[1:]],[b[0].a,b[0].b,b[0].c,*b[1:]]))
def audit_and_time(n,kind):
 sz=os.environ['CSIZE']
 name='scale_'+sz+'_'+str(n)+'_'+kind
 if (xlog.OUT/(name+'.json')).exists():return
 attrs=dict(num=n,variant=kind,source=pdigest(Path(__file__)),kernel=pdigest(Path(kr.__file__)),cpu_ids=sorted(os.sched_getaffinity(0)),tiling=pdigest(Path(sys.modules['review_tile'].__file__)),
            threads={k:os.environ[k]for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')})
 assert len(attrs['cpu_ids'])==1
 L=[];V=[]
 for t in (14,22,24):
  for phase in (['steady','rebuild'] if kind=='base' else ['steady']):
   checked=[]
   def step(*args):
    x=batched(*args,step=8)
    if not checked:
     # Very first, untimed warmup. Do not allocate a second full-scale copy here.
     # Exact coefficient hashes are compared with the independently launched process.
     checked.append(fingerprint(x))
    return x
   def fingerprint(x):
    a=hashlib.sha256()
    for u in (x[0].a,x[0].b,x[0].c,*x[1:]):a.update(np.ascontiguousarray(u).tobytes())
    return a.hexdigest()
   def big(*args):
    x=original(*args)
    if not checked:checked.append(fingerprint(x))
    return x
   kr.dense_coeff=(big if kind=='base' else step)
   # Two excluded warmups and twenty accepted repeats. Identical inputs for both implementations.
   rows,mat,plans,packet=case(sz,n,t,20,phase)
   assert len(checked)==1
   for r in rows:r.update(coefficient_sha=checked[0],variant=kind)
   for r in mat:r.update(variant=kind)
   L+=rows;V+=mat
 assert len(set((r['t'],r['wire'])for r in L))==3
 assert len(set((r['t'],r['coefficient_sha'])for r in L))==3
 attrs.update(plans=plans,ref=packet,source_libs={m.__name__:pdigest(Path(m.__file__))for m in[b,qd,dual,sys.modules["panels"],sys.modules["reference"],sys.modules["rules"]]})
 xlog.write(name,dict(stages=L,kernels=V),attrs)
if __name__=='__main__':
 n=int(sys.argv[1]);kind=sys.argv[2]
 assert n in (12,24,48,96)and kind in ('base','tile')
 os.sched_setaffinity(0,{sorted(os.sched_getaffinity(0))[-1]})
 audit_and_time(n,kind)
