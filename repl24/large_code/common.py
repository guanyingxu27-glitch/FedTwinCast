"""Local phase-aware access. Future score data never exposed by default."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="2";os.environ["OMP_NUM_THREADS"]="2";os.environ["MKL_NUM_THREADS"]="2"
from stream_data import R,D,O,np,sha,json,save,write_stats
import time,hashlib
V=2048;H=2048;RANK=32;SCALE=5.;K=5
roles=['old','reference','cal','new','rolling','gap']
ranges={'rolling':(160,440,720),'gap':(96,288,480)}
def pathsave(path,**kwargs):
    if path.exists():raise FileExistsError(path)
    t=path.with_suffix('.partial')
    with t.open('wb') as f:np.savez(f,**kwargs)
    t.rename(path)
def load(path):
    with np.load(path,allow_pickle=False) as f:return dict(f)
