if not __debug__:raise SystemExit('Run with assertions enabled')
from pathlib import Path
from hashlib import sha256
import io,tarfile,json,sys
import numpy as np
src=Path(sys.argv[1]);dest=Path(sys.argv[2])
rows={};tasks=['massive','banking','clinc']
def sig(b):return sha256(b).hexdigest()
def digest(x):return sig(np.ascontiguousarray(x).tobytes())
def fromarc(f,key):
 data=f.extractfile(key+'.npz').read()
 meta=json.loads(f.extractfile(key+'.json').read())
 assert sig(data)==meta['sha']
 return np.load(io.BytesIO(data)),meta
with tarfile.open(src/'cell_trace_v1.tar.gz','r:gz')as f,tarfile.open(src/'heldout_v1.tar.gz','r:gz')as g:
 for task in sorted(tasks):
  for sd in range(62001,62007):
   for j in [1,4,7,10,13,16]:
    key=f'{sd}_{j:02d}'
    q,m=fromarc(f,'tasks/'+task+'/cell/'+key)
    e,h=fromarc(g,'tasks/'+task+'/infer_cell/'+key)
    assert m['ms']==30 and h['panel_file']==m['sha'] and h['panel']==m['panel']==j
    assert list(e['version'])==[8,16,24]
    key=task+'_'+key
    rows[key+'_sha']=np.asarray([m['sha'],h['sha'],digest(q['wire']),digest(q['wire2']),digest(q['loss']),digest(e['preds']),digest(e['identity']),digest(e['y']),digest(e['receiver']),digest(e['methods'])])
    rows[key+'_fit']=q['fit'];rows[key+'_codes']=q['choice'].astype('u2')
    rows[key+'_fee']=q['bytes']
    q.close();e.close()
file=dest/'table4_sealed.npz'
if not file.exists():np.savez_compressed(file,**rows)
with np.load(file)as r:assert set(r.files)==set(rows)and all(np.array_equal(r[k],a)for k,a in rows.items())
print(len(rows)//4,file.stat().st_size,sig(file.read_bytes()))
