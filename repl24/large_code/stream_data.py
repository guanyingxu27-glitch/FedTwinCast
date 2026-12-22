"""Choose clients using only order, coverage and a fixed identifier hash. No label-based filtering."""
from pathlib import Path
import collections,csv,hashlib,html,io,json,re,sys,zipfile
from datetime import datetime
import numpy as np
R=Path('/root/tmc190/src')
import os
D=R.parent/'data';O=R.parent/'repl24'/'large'/os.environ['TMC_TASK']
assert O.is_dir()
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,b):
    if isinstance(b,str):b=b.encode('utf8')
    if p.exists():assert p.read_bytes()==b,p
    else:
        with p.with_suffix(p.suffix+'.tmp').open('xb') as f:f.write(b)
        p.with_suffix(p.suffix+'.tmp').rename(p)
def write_stats(p,x):save(p,json.dumps(x,indent=2,ensure_ascii=False))
