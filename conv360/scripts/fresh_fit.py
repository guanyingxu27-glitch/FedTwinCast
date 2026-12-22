"""Run the fixed cohort, checking schedules without requiring a first-cohort LR sweep.
Preparations come from fresh.py prepare. No seed in this cohort has an LR search.
Use this file for all training, not the legacy Paired constructor in viewtrain.py.
"""
from fresh import *
class Replication(Refresh):
 def __init__(self,d,seed):
  ready(seed)
  self.d=d;self.test=True;self.mode='held';self.seed=seed
  self.frozen=json.loads(sealed().read_text())
  assert self.frozen['codes']==book() and self.frozen['scope']=='held'
  self.view=view=Joint(d,seed,Branch(*PARS['branch']),True)
  self.config=prep_long(d,seed,360)
  bank,A,B,head,(owner,active,batches)=self.config
  self.fset=Record(d,1,True);self.hset=Record(d,3,True);self.valid=Record(d,2,True)
  self.diffs=view.demo(A,B,head)
  self.newbank=None;self.sub=None
  self.roster=hashfields(owner,active,batches)
  # Independently replay the full roster and minibatch stream before any learner runs.
  players=np.random.default_rng(88491+seed)
  assert np.array_equal(owner,players.permutation(64)%24)
  assert np.array_equal(np.sort(active.reshape(120,24),axis=1),np.broadcast_to(np.arange(24),(120,24)))
  assert np.all(d.meta[batches,1]==1)
  assert np.all(owner[d.clients[batches]]==active[:,None,:,None])
  assert np.all(np.diff(np.sort(batches,axis=-1),axis=-1)>0)
  self.group=group
  self.extra=json.loads(expath.read_text())
  assert self.extra['primary']==sha(sealed())
  self.schedule=self.config[-1]
  owner,active,batches=self.schedule
  assert self.roster==hashfields(owner,active,batches)
  self.shards=np.where(d.meta[:,1]==1,d.clients,-1)
  samples=[np.flatnonzero((d.meta[:,1]==1)&np.isin(self.shards,np.flatnonzero(owner==i)))for i in range(24)]
  k=int(d.meta[:,3].max())+1
  self.freq=np.stack([np.bincount(d.meta[x,3],minlength=k) for x in samples])
  assert self.freq.sum()==(d.meta[:,1]==1).sum() and self.freq.sum(1).min()>=8
  path=root/'schedules'/(str(seed)+'.json')
  path.parent.mkdir(parents=True,exist_ok=True)
  info=dict(model=SZ,task=TASK,seed=seed,assignment=group,setup=sha(start(seed)),plan=protocol,
            training=sha(Path(__file__)),roster=self.roster,selection=sha(expath),bytes=self.view.cost)
  with path.with_suffix('.lock').open('a') as fd:
   fcntl.flock(fd,fcntl.LOCK_EX)
   if not path.exists():stamp(path,info)
   assert json.loads(path.read_text())==info
if __name__=='__main__':
 a=argparse.ArgumentParser()
 a.add_argument('--seeds',type=int,nargs='+',choices=SEEDSET,default=SEEDSET)
 a.add_argument('--methods',nargs='+',choices=order,default=order)
 a=a.parse_args()
 assert __debug__
 d=None
 for seed in a.seeds:
  if not start(seed).is_file():continue
  u=None
  for name in a.methods:
   p=file(group,seed,name)
   p.parent.mkdir(exist_ok=True,parents=True)
   with p.with_suffix('.lock').open('a')as fd:
    try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:continue
    if ok(p,seed,group,name):continue
    if d is None:d=Last(.14)
    if u is None:u=Replication(d,seed)
    u.rerun(name)
  del u
 print('FRESH_END',SZ,TASK,'training',flush=True)
