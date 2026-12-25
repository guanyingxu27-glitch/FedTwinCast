if not __debug__:raise SystemExit('Run with assertions enabled')
from inference import *
from pathlib import Path
import os,time,sys
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
base=Path('/root/tmc190/paired360');out=base/'table4'/TASK
out.mkdir(parents=True,exist_ok=True)
seals=base/'sealed/table4_sealed.npz'
assert os.environ['CSIZE']=='q15'
assert pdigest(seals)=='3a2c136231854f150d88c429e0bcb7b209fbca15d55982550fe9712f82d74dad'
rpath=ROOT/'cell/radio.npz'
radio=b.load(rpath)
arms=RULES+['local_projection']+list(LINKS)+['complete']
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
@torch.no_grad()
def run(last,sd):
 bank=taskbank(sd);sample=Dataset(last,bank,3);extra=Down(bank)
 assert len(bank.C)==25
 with np.load(seals) as g:
  for j in (1,4,7,10,13,16):
   start=time.perf_counter()
   key=TASK+f'_{sd}_{j:02d}';f=out/(key+'.npz')
   seal=f.with_suffix('.json')
   if seal.is_file():
    memo=json.loads(seal.read_text())
    assert memo['sha']==pdigest(f) and memo['src']==pdigest(Path(__file__))
    continue
   assert radio['deadline'][j]==30
   cert=g[key+'_sha']
   assert [digest(a)for a in [sample.idx,sample.y,sample.who,np.asarray(arms)]]==list(cert[6:]),([digest(a)for a in [sample.idx,sample.y,sample.who,np.asarray(arms)]],cert[6:])
   fit=g[key+'_fit'];on=g[key+'_codes']
   raw=[];sent=[];pred=[];details=[];decloss=[]
   rx=radio['mask'][j].astype('i4')
   ctrl=extra.stream(rx[1],rx[2])
   state=b.initial(24,bank)
   for t,row in enumerate(orig(bank,radio['prior'][j]),1):
    frames=b.encode(row,t);source=Packet.parse(frames,t)
    raw.append(np.frombuffer(b''.join(frames),'u1'))
    alt=[];packet=[]
    if t>=14:
     labels=np.unique(state[2]).astype('i4')
     gains=fit[t-14,labels].astype('f8')
     pair=(gains[:,:,0]/127.,gains[:,:,1]/255.)
     for k in range(5):
      code=on[t-14,k,labels].astype('i4')
      data=b.encode(update_gains(row,labels,pair,code),t)
      wire=dual.dual(frames,data,labels.tolist(),code!=0,t)
      assert sum(map(len,wire))+280==8432
      image=np.frombuffer(b''.join(wire),'u1');packet.append(image)
      alt.append(raw_alt(image,t))
     if t in [16,24]:sent.append(packet)
    groups,code=local_bytes(frames,bank.C[t],t)
    r=rx[0,:,t-1];previous=state
    state=source.forward(previous,r)
    points=[state[0]]*5
    if t>=14:
     for k,(front,work)in enumerate(alt):
      assert all(np.array_equal(a0,a1)for a0,a1 in zip(front.forward(previous,r),state))
      points[k]=work.forward(previous,r)[0]
     assert np.array_equal(points[0],state[0])
    loc,_,_=paired_work(state[0],groups,code,r,bank,bank.C[t])
    nxt,ref,_=next(ctrl)
    assert nxt==t
    points+=[loc]+list(ref)
    seen={};preds=[];params=[]
    for x in points:
     sig=digest(x)
     if sig not in seen:
      seen[sig]=(sample.predict(bank.decode(x)),wb(x-bank.C[t],bank.weight))
     pp,zz=seen[sig];preds.append(pp);params.append(zz)
    preds.append(sample.full(t))
    pred.append(preds);decloss.append(params)
   old=np.array(pred)[[7,15,23]]
   checks=[digest(u) for u in [raw,sent,np.asarray(decloss)[:,:6],old]]
   assert checks==list(cert[2:6]),('check',key,[a==b0 for a,b0 in zip(checks,cert[2:6])],old.dtype)
   with f.with_suffix('.tmp').open('wb')as o:
    np.savez_compressed(o,y=sample.y,who=sample.who,pred=np.asarray(pred,'u1'),loss=decloss,fees=g[key+'_fee'],methods=arms)
   f.with_suffix('.tmp').replace(f)
   seal.write_text(json.dumps(dict(sha=pdigest(f),src=pdigest(Path(__file__)),target=pdigest(O/f'intent_a_{sd}.npz'),sealed=pdigest(seals),radio=pdigest(rpath),archived=list(cert[:2]),methods=arms,seconds=time.perf_counter()-start),sort_keys=True))
   print('SAVED',key,round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':
 d=Last(.075)
 for s0 in sys.argv[1:]:run(d,int(s0))
