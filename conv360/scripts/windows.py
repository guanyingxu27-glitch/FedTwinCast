"""Actual downlink windows for the 360-round closed loop. No synthetic mask repetition."""
from broadcast import *
import feedback as fb
import csv
root=ROOT/'conv360'
file=Path('/dev/shm/r190-tmc-3b/radio-5g-observed.npz')
assert pdigest(file)=='b30ac053c0c2ee8ff3c7b4c7e715d155ecfdc211c76b514ac7a645b1d63e8b4c'
assert pdigest(ROOT/'data/panels.npz')=='b890b4a6ece855684fe8d45abefa9d102fb4316e827630a8fd8c7bfa97bdc2ea'
with np.load(file,allow_pickle=False) as f:original=f['times'];tags=f['keys']
with np.load(ROOT/'data/panels.npz',allow_pickle=False) as f:
 ids=f['ids'];hardware=f['hardware'];assign=f['name'];train=f['train'];short=f['mask']
assert ids.shape==(15,24) and len(np.unique(ids))==360
def load_mask(ticks):
 times=original[ids]
 mid=ticks[:,None]+np.arange(10)
 assert np.all(np.diff(ticks)>=10) and ticks[-1]+9<20000
 a=times[:,:,1,mid]
 flags=np.isfinite(a)&((a-times[:,:,0,ticks,None])<=8.)
 return flags.astype('u1')
def blocks(n):
 limits=np.linspace(5000,20000,n+1,dtype='i4')
 return (limits[:-1]+limits[1:]-10)//2
a0=np.arange(0,4000,10,dtype='i4');x=load_mask(a0)
assert np.array_equal(x,train)
assert np.array_equal(load_mask(blocks(24)),short)
n=360
begin=blocks(n);observed=load_mask(begin)
assert observed.shape==(15,24,n,10) and begin.min()>=5000
prior=b.smooth_prior(b.index(x.reshape(-1,400,10).astype('i4')),horizon=n)
ack=[];hist=[];summary=[]
for ident,record in enumerate(observed):
 raw,frames,reports,ws,digits,timer=fb.path_col(record[:,:13].astype('i4').transpose(1,0,2))
 priorq=1;priorv=0;prep=[];stats=[];base=256**98
 for u in range(12):
  priorq,priorv,part=fb.advance(priorq,priorv,ws[u],digits[u],base)
  prep.append(part)
  stats.append(len(frames[u])-12+len(part))
  assert stats[-1]<=128
 tail=fb.byte_width(priorq);assert tail<=98
 packed=fb.pack_vector(raw[12],1024).to_bytes(30,'little')+priorv.to_bytes(tail,'little')
 assert len(packed)<=128
 part=fb.unpack_vector(int.from_bytes(packed[:30],'little'),1024,24)
 rank=fb.recover(ws[:12],prep,int.from_bytes(packed[30:],'little'),base)
 recovered=[];labels=[0]*24;prev=[24]+[0]*131
 for r,packet in enumerate(frames[:12],1):
  tab,y,w0,n2,prev=fb.public_decode(prev,packet,r)
  rank,i=divmod(rank,w0)
  labels,out=fb.decode_round(labels,(tab,y,w0,n2),i)
  recovered.append(out)
 assert rank==0
 recovered.append(part);assert recovered==raw
 assert np.array_equal(ALL[np.array(recovered).T],record[:,:13])
 hist.append(recovered)
 cost=stats+[len(packed)]+[30]*(n-13)
 ack.append(24*41+40+np.array(cost))
 summary.append([ident,assign[ident],hardware[ident],int(record.sum()),int(record.size),int((record.sum(2)==0).sum()),int((record.sum(2)==10).sum()),sum(map(len,prep)),tail,len(packed),max(cost)])
 print('ACK',summary[-1],flush=True)
f=root/'analysis/masks360.npz'
with f.open('xb') as buf:
 np.savez_compressed(buf,observed=observed,starts=begin,ids=ids,hardware=hardware,assign=assign,prior=prior,history=np.array(hist),feedback=ack)
with (root/'analysis/masks360.csv').open('x',newline='') as buf:
 w=csv.writer(buf);w.writerow('link name hardware received expected empty complete prepaid tail confirm_payload max_payload'.split());w.writerows(summary)
print('MASKS',pdigest(f),observed.mean(),int(observed.size),int(observed.sum()))
