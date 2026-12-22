"""Protocol-preserving extraction of CellReplay downlink opportunities."""
from pathlib import Path
import numpy as np,zipfile,json,hashlib
from dataclasses import dataclass
from feedback import audit,dump
ROOT=Path('/root/tmc190')

LIMITS=(25,30,40);N=24;T=24;STEP=1000;MTU=1400
FULL=(1,1,3,6,6,6,6,6,6,6)
PAID=(1,1,3,6,5,5,5,5,5,5)
def packet_index(layout):
    use=[];left=MTU;cur=0
    for r in layout:
        size=56+192*r
        if not size<=MTU:raise ValueError('oversize')
        if size>left:cur+=1;left=MTU
        use.append(cur);left-=size
    return np.array(use,'i4')
IX=packet_index(FULL)
np.testing.assert_array_equal(IX,packet_index(PAID))
np.testing.assert_array_equal(IX,[0,0,0,1,2,3,4,5,6,7])
@dataclass
class Light:
    when:np.ndarray
    base:np.ndarray
    release:np.ndarray
def table(archive,name,need):
    rows=[]
    for raw in archive.open(name):
        a=list(map(int,raw.split()))
        if not (len(a)>2 and a[2]==0 and a[2:]==sorted(a[2:]) and a[1]>=0):raise ValueError(name)
        rows.append(a[:need+2]+[-1]*max(0,need+2-len(a)))
    c=np.array(rows,'i8')
    assert c[0,0]==0 and np.min(np.diff(c[:,0]))>0
    return Light(c[:,0],c[:,1],c[:,2:])
def service(data,time):
    j=np.searchsorted(data.when,time,'right')-1
    assert j.min()>=0 and j.max()<len(data.when)-1
    ratio=(time-data.when[j]).astype('f')/(data.when[j+1]-data.when[j]).astype('f')
    base=(data.base[j].astype('f')+ratio*(data.base[j+1]-data.base[j]).astype('f')).astype('i8')
    extra=data.release[j]
    d=base[...,None]+extra
    # A missing suffix would require the heavy-queue branch. Declare unserved
    # beyond the measured light train, log bounds, and verify held-out coverage.
    return np.where(extra<0,10**6,d),j

def opportunities(size):
 left=MTU;k=0;out=[]
 for s in size:
  if int(s)>left:k+=1;left=MTU
  left-=int(s);out.append(k)
  assert left>=0
 return np.array(out)
def cell_data():
 src=ROOT/'data/timing.npz'
 ref=json.loads((src.with_suffix('.json')).read_text())
 assert hashlib.sha256(src.read_bytes()).hexdigest()==ref['timing']
 z=np.load(src)
 x=ROOT/'data/light_originals.zip'
 assert hashlib.sha256(x.read_bytes()).hexdigest()=='d5bd5590a4b3d13db678cccacfce81ff520b8e0586782c9801e274f2d1b14bf5'
 root=ROOT/'cell';root.mkdir(exist_ok=True)
 delays=[];profiles=[];ix=[]
 sizes=np.array([56+192*np.array(PAID),56+192*np.array(FULL),56+34*np.array([26]*6+[25]*4)])
 assert sizes.sum(-1).tolist()==[8432,9584,9264]
 tableidx=np.array([opportunities(s) for s in sizes])
 with zipfile.ZipFile(x) as archive:
  for p,(name,deadline,t) in enumerate(zip(z['tag'],z['deadline'],z['time'])):
   d=table(archive,name+'/down-delay-light-pdo',10)
   rows,idx=service(d,t)
   np.testing.assert_equal(idx,z['source'][p])
   np.testing.assert_equal(rows[...,IX],z['delivery'][p])
   # All opportunities, including a possibly unserved suffix, are retained.
   ix.append(idx);delays.append(rows)
   masks=(rows[...,tableidx]<=deadline).transpose(2,0,1,3).astype('i4')
   assert np.array_equal(masks[0],masks[1])
   np.testing.assert_array_equal(masks[0].sum(-1),z['caps'][p])
   profiles.append(masks)
   record=audit(masks[0].transpose(1,0,2),[128],f'c{p:02d}-n24',True)
   entry=record['tests'][0]['values'][11]
   assert entry['feasible']
   print(p,name,'ms',deadline,'mean',masks.mean((1,2,3)).round(4),'missing opportunities',int(np.sum(rows>=10**6)),'feedback',entry['total_payload'],flush=True)
 np.savez_compressed(root/'radio.npz',delays=delays,mask=profiles,ix=ix,tag=z['tag'],deadline=z['deadline'],prior=z['prior'],sizes=sizes,opportunities=tableidx)
 dump(root/'sources.json',dict(original=ref['inputs'],derived=ref['timing'],light=hashlib.sha256(x.read_bytes()).hexdigest(),radio=hashlib.sha256((root/'radio.npz').read_bytes()).hexdigest()))
if __name__=='__main__':cell_data()
