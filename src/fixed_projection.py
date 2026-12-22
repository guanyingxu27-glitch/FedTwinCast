"""Post hoc stress check: apply the already-frozen CellReplay local control on the 5G panels.
Never overwrite primary tests or predictions. No search or refitting."""
from inference import *
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
def test(seed,d):
 folder=O/'supplement';folder.mkdir(exist_ok=True)
 bank=taskbank(seed);plans=load_plans(O/f'plans_{seed}.npz')
 held=Dataset(d,bank,3);series=links()[1];weight=bank.weight
 archive=[]
 for t,plan in enumerate(plans,1):
  frames=b.encode(plan,t)
  sets,codes=local_bytes(frames,bank.C[t],t)
  offered=[lp.embed(f,t,j,codes) for j,f in enumerate(frames,1)]
  archive.append((Packet.parse(frames,t),sets,codes,offered))
 for panel,mask in enumerate(series):
  path=folder/f'{seed}_{panel:02d}.npz';stamp=path.with_suffix('.json')
  if stamp.exists():assert pdigest(path)==json.loads(stamp.read_text())['sha'];continue
  st=b.initial(24,bank);signals=[];eff=[];out=[];details=[]
  raw=b.load(O/'main'/path.name);ref=b.load(O/'infer_main'/path.name)
  assert np.array_equal(ref['y'],held.y) and np.array_equal(ref['receiver'],held.who)
  for t,(packet,groups,codes,offered) in enumerate(archive,1):
   m=mask[:,t-1,:];st=packet.forward(st,m)
   local,floor,offers,changes=lp.sweep(st[0],groups,codes,m,weight)
   base=wb(st[0]-bank.C[t],weight);delta=wb(local-bank.C[t],weight)-base
   assert np.max(delta+floor)<1e-8
   eff.append(np.stack((base,delta,floor)))
   signals.append([offers,changes])
   if t>=14:
    np.testing.assert_allclose(base,raw['outcome'][t-14,0,:,0],rtol=1e-13,atol=1.e-9)
   if t in REPORT_V:
    pred,det=held.score(local,t)
    details.append(det);out.append(pred)
    # Per-packet receiver with the missing frames actually omitted, instead of a boolean filter.
    for ix in (0,11,23):
     sub=[p if flag else None for p,flag in zip(offered,m[ix])]
     left,_,got=lp.receive(sub,t)
     reduced=lp.grouped(left,t)
     loc=lp.sweep(st[0][ix:ix+1],reduced,got,m[ix:ix+1],weight)[0]
     assert np.max(abs(local[ix]-loc[0]))<1.e-10
  writer(path,base_difference_bound=eff,usage=signals,detail=details,pred=out,y=held.y,receiver=held.who,
    bytes_per_version=8432,version=REPORT_V)
  dump(stamp,dict(task=TASK,seed=seed,profile=panel,sha=pdigest(path),original=pdigest(O/'main'/path.name),
     label='post hoc use of frozen CellReplay projection on gNB traces',forced_drop=9))
 print('SUPPLEMENT',TASK,seed,flush=True)
if __name__=='__main__':
 d=Last(.13)
 for word in sys.argv[1:]:test(int(word),d)
