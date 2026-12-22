"""Finite list of independent coded Fed-SB controls. No automatic job spawning."""
import sys,os,subprocess,fcntl,hashlib,json,argparse
from pathlib import Path
C=Path('conv360')
assert __debug__
p=argparse.ArgumentParser()
p.add_argument('size',choices=('q15','q30'))
p.add_argument('arm',choices=('original','shared'))
p.add_argument('--tasks',nargs='+',choices=('massive','clinc','banking'),default=['massive','clinc','banking'])
p.add_argument('--block',type=int,choices=(1,3,5,15),default=5)
args=p.parse_args()
assert os.environ['CSIZE']==args.size
work=C/'analysis/sb_wire'/args.arm/args.size
stage=C/'aux'/('sb_'+args.arm+'_'+args.size)
stage.mkdir(exist_ok=True,parents=True)
count=0
for start in range(0,15,args.block):
 for seed in range(62001,62007):
  for task in args.tasks:
   q=work/task
   ids=list(range(start,start+args.block))
   paths=[q/f's{seed}_p{j:02d}_k{k}.json' for j in ids for k in [6,3]]
   if args.arm=='shared' and not (C/'analysis/readout'/args.size/task/(str(seed)+'_held.json')).is_file():continue
   if all(f.is_file() for f in paths):continue
   with (stage/(task+'_'+str(seed)+'.active')).open('a') as fd:
    try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:continue
    if all(f.is_file() for f in paths):continue
    print('SB',args.size,args.arm,task,seed,ids,flush=True)
    subprocess.run([sys.executable,'-B','conv360/scripts/sbwire.py',args.arm,str(seed),*map(str,ids)],
     env=dict(os.environ,TMC_TASK=task),check=True)
    for f in paths:
     assert json.loads(f.read_text())['sha']==hashlib.sha256(f.with_suffix('.npz').read_bytes()).hexdigest(),f
    count+=1
print('END_GROUP',args.size,args.arm,args.tasks,count,flush=True)
