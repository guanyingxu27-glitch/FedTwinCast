"""Run a finite partition of the verification, training or wireless benchmark.
File locks only exclude duplicate work across manually launched GPU workers.
No sleep loop. Jobs with unavailable inputs or an active lock are skipped.
"""
from pathlib import Path
import hashlib,json,os,sys,time,subprocess,fcntl,argparse
R=Path('/root/tmc190')
C=R/'conv360';S=C/'scripts';EX=C/'analysis'
assert R==Path.cwd()
parser=argparse.ArgumentParser()
parser.add_argument('phase',choices=('val','held','radio'))
parser.add_argument('family',choices=('codec','other','expensive','all'))
parser.add_argument('--pairs',nargs='+',default=[])
parser.add_argument('--seeds',type=int,nargs='+',default=list(range(62001,62007)))
parser.add_argument('--idx',type=int,nargs='+',default=list(range(7)))
parser.add_argument('--links',type=int,nargs='+',default=list(range(15)))
parser.add_argument('--offset',type=int,default=0)
args=parser.parse_args()
assert all(62001<=s<=62006 for s in args.seeds)
assert set(args.idx)<=set(range(7)) and set(args.links)<=set(range(15))
plan=json.loads((S/'readout.json').read_text())
names={'codec':['fedtwincast'],'other':['right','fedex','rot','ffa','fedsb','avg'],'expensive':['flex','fedotab']}
names['all']=sum(names.values(),[])
assert sorted(names['all'])==sorted(plan['rates'])
assert all(len(k)==7 for k in plan['rates'].values())
choices=[x+'_'+t for x in ['q15','q30'] for t in ['massive','banking','clinc']]
packs=args.pairs or choices
assert set(packs)<=set(choices)
jobs=[]
if args.phase=='val':
 for mm in names[args.family]:
  for k in (args.idx if mm=='fedtwincast' else [None]):
   for seed in args.seeds:
    for pair in packs:
     # Quick methods amortize process startup by doing one seven-rate sweep.
     # Keep per-method locks disjoint between workers.
     jobs.append((pair,seed,mm,k))
elif args.phase=='held':
 for seed in args.seeds:
  for pair in packs:
   for mgroup in ['core','others']:
    jobs.append((pair,seed,mgroup,None))
else:
 for t0 in range(0,len(args.links),3):
  for seed in args.seeds:
   for pair in packs:
    jobs.append((pair,seed,'panel',tuple(args.links[t0:t0+3])))
jobs=jobs[args.offset:]+jobs[:args.offset]
rd=C/'aux'/('work_'+args.phase)
rd.mkdir(exist_ok=True)
def path(x,t,sd,kind,m,i):
 return EX/'paired'/x/t/kind/f'{m}_{sd}_{i}.json'
def issued(x,t,sd):
 return (EX/'readout'/x/t/f'{sd}.json').is_file()
def tasks():
 for pair,sd,m,k in jobs:
  x,t=pair.split('_')
  if not issued(x,t,sd):continue
  ck=EX/'triallock'/x/(t+'.json')
  if args.phase!='val' and (not ck.exists() or not (EX/'readout'/x/t/(str(sd)+'_held.json')).exists()):continue
  s=str(sd)
  if args.phase=='val':
   ids=[k] if k is not None else args.idx
   files=[path(x,t,sd,'val',m,i) for i in ids]
   cmd=['viewtrain.py','val','--seeds',s,'--methods',m,'--idx',*map(str,ids)]
   name=f'{pair}_{sd}_{m}_{k}'
  elif args.phase=='held':
   seq=['fedtwincast'] if m=='core' else [name for name in names['all'] if name!='fedtwincast']
   box=json.loads(ck.read_text())['choice']
   files=[path(x,t,sd,'held',p,box[p]) for p in seq]
   cmd=['viewtrain.py','held','--seeds',s,'--methods',*seq]
   name=f'{pair}_{sd}_{m}'
  else:
   files=[EX/'view_radio'/x/t/f's{sd}_p{i:02d}.json' for i in k]
   cmd=['viewradio.py',s,*map(str,k)]
   name=f'{pair}_{sd}_{m}_{k[0]}'
  if all(p.exists() for p in files):continue
  yield x,t,name,cmd,files
runs=0
for x,t,title,cmd,files in tasks():
 with (rd/(title+'.lock')).open('a') as fd:
  try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:continue
  if all(p.exists() for p in files):continue
  flags=['bash','-c','source conv360/scripts/env.sh; set_model_size "$1"; export TMC_TASK="$2"; shift 2; exec python "$@"','run',x,t,'conv360/scripts/'+cmd[0],*cmd[1:]]
  print('LAUNCH',args.phase,title,time.time(),flush=True)
  subprocess.run(flags,check=True)
  assert all(p.is_file() and p.with_suffix('.npz').is_file() for p in files)
  runs+=1
print('END_SWEEP',args.phase,args.family,runs,flush=True)
