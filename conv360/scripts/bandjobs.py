"""Explicit batch of isolated delivery projections. Each comparison replays the same training targets."""
import argparse,sys,fcntl,os,subprocess
from pathlib import Path
C=Path('conv360')
a=argparse.ArgumentParser()
a.add_argument('size',choices=['q15','q30'])
a.add_argument('--tasks',nargs='+',choices=['banking','massive','clinc'],default=['banking','massive','clinc'])
a.add_argument('--seeds',type=int,nargs='+',choices=range(62001,62007),default=range(62001,62007))
a.add_argument('--phase',choices=['confirm'],default='confirm')
cfg=a.parse_args()
assert __debug__ and os.environ['CSIZE']==cfg.size
done=0
for sd in cfg.seeds:
 for task in cfg.tasks:
  dest=C/'analysis/bands'/cfg.size/task/f'{sd}.json'
  if dest.is_file():continue
  with (C/'aux'/('bandctrl_'+cfg.size+'_'+task+'_'+str(sd)+'.lck')).open('a') as f:
   try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:continue
   if dest.is_file():continue
   if not (C/'analysis/endpoint'/cfg.size/task/f'{sd}.json').is_file():raise FileNotFoundError('Missing delivery control')
   print('BAND_START',cfg.size,task,sd,flush=True)
   subprocess.run([sys.executable,'-B','conv360/scripts/detail.py',str(sd)],env={**os.environ,'TMC_TASK':task},check=True)
   assert dest.is_file()
   done+=1
print('BAND_DONE',cfg.size,done)
