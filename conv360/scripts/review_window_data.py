"""Rebuild all five CellReplay deadlines. No model, evaluation, or parameter choice."""
from pathlib import Path
import cell_inputs as ci
import review_sync as a
import feedback as f
import zipfile,numpy as np,json,sys
spec=a.S/'review_window_plan.json'
opt=json.loads(spec.read_text())
def prior(k):
 base=np.zeros(len(k)-23,'i4');P=[]
 for j in range(24):
  v=k[j:j+len(base)]
  joint=np.bincount(base*11+v,minlength=132).reshape(12,11)/len(base)
  p=joint+.0001*(.999*joint.sum(0)+.001/11)[None,:]
  P.append(p/p.sum(1,keepdims=True))
  base=np.where(v>0,v,np.where(base>0,11,0)).astype('i4')
 return np.stack(P)
def write(p,info,**data):
 tmp=p.with_suffix('.partial')
 doc=p.with_suffix('.json')
 assert not p.exists() and not doc.exists()
 with tmp.open('wb')as dst:np.savez_compressed(dst,**data)
 tmp.replace(p)
 info.update(sha=a.dig(p),plan=a.dig(a.plan),window=a.dig(spec))
 tmp.write_text(json.dumps(info,sort_keys=True));tmp.replace(doc)
def present(p):
 doc=p.with_suffix('.json')
 if not doc.exists():return False
 info=json.loads(doc.read_text())
 assert info['sha']==a.dig(p) and info['plan']==a.dig(a.plan) and info['window']==a.dig(spec)
 return info
def prepare(src):
 out=a.OUT/'window_recipe.npz'
 if present(out):return
 radio=a.R/'cell/radio.npz'
 ix=[];pri=[];seen=[];actual=[];allcost=[]
 with np.load(radio,allow_pickle=False)as ref,zipfile.ZipFile(src)as archive:
  assert len(ref['tag'])==18
  tags=[str(d)for d in ref['tag'][::3]]
  assert len(set(tags))==6
  for k,tag in enumerate(tags):
   # Both the paper's trimmed subset and the public CellReplay release use these trailing paths.
   def name(s):
    take=[v for v in archive.namelist() if v.endswith(tag+'/'+s)]
    assert len(take)==1,(tag,s,take)
    return take[0]
   d=ci.table(archive,name('down-delay-light-pdo'),10)
   if a.dig(src)=='d5bd5590a4b3d13db678cccacfce81ff520b8e0586782c9801e274f2d1b14bf5':
    meta=json.loads((a.R/'data/timing.json').read_text())
    assert meta['timing']=='66e7ef999b34bca7839a0d8e71fc30ade21ef6e130566a1c7d83dfad6cee5724'
    assert a.dig(a.R/'data/timing.npz')==meta['timing']
    end=int(meta['conditions'][k*3]['ms'])
    assert meta['conditions'][k*3]['trace']==tag
   else:
    assert a.dig(src)=='1c69bfec9bea73814c56304ddd166c9975bbbd642e5d64428a06f6e57f395be3'
    u=ci.table(archive,name('up-delay-light-pdo'),1)
    end=min(d.when[-1],u.when[-1])
   train=np.arange(0,int(.2*end)-1000,1000,dtype='i8')
   edges=np.linspace(int(.25*end),int(end)-1,25,dtype='i8')
   assert min(np.diff(edges))>=24000
   t0=(edges[:-1]+edges[1:]-24000)[:,None]//2+np.arange(24)*1000
   obs,stop=ci.service(d,train);held,start=ci.service(d,t0)
   assert stop.max()+1<start.min()
   for ms in opt['windows']:
    m=(held[...,ci.IX]<=ms).astype('i4')
    a0=(obs[...,ci.IX]<=ms).sum(-1).astype('i4')
    prior0=prior(a0)
    if ms in opt['match']:
     j=k*3+opt['match'].index(ms)
     assert str(ref['tag'][j])==tag and int(ref['deadline'][j])==ms
     assert np.array_equal(ref['mask'][j,0],m) and np.array_equal(ref['prior'][j],prior0)
    tab=f.audit(m.transpose(1,0,2),[128],f'dl{k}_{ms}',False)
    c=tab['tests'][0]
    z=c['values'][11]
    assert z['feasible'] and z['peak_payload']<=128
    fees=[c['fixed'],sum(tab['group'][:12]),z['paid'],z['tail'],360,z['peak_payload']]
    assert fees[0]==24*(8432+41*24+40) and sum(fees[1:5])==z['total_payload']
    assert sum(fees[:5])<=24*9584
    ix.append(k);pri.append(prior0);seen.append(ms);actual.append(m);allcost.append(fees)
    print('FEEDBACK',k,ms,round(m.mean()*100,3),sum(fees[:5]),flush=True)
 meta=dict(code=a.dig(Path(__file__)),input=a.dig(src),radio=a.dig(radio),ci=a.dig(Path(ci.__file__)),codec=a.dig(Path(f.__file__)))
 write(out,meta,link=ix,ms=seen,mask=actual,prior=pri,fees=allcost)
 print('WINDOWS_OK',a.dig(out))
if __name__=='__main__':prepare(Path(sys.argv[1])if len(sys.argv)>1 else a.R/'data/light_originals.zip')
