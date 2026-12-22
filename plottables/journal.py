"""Paired curves for the article. Every marker is an observed checkpoint.
Use the expanded grid of six external methods and constant blue for FTC.
The nominal comparisons, factor averaging and full calibration study are
retained in the experimental atlas. This code only reads audited tables.
"""
import dossier as d
from dossier import FTC
def build():
 d.ALT=[m for m in d.METH if m!='avg']+['low','shaped']
 assert d.ALT==['ffa','flex','rot','fedex','fedotab','fedsb','right','fedtwincast','low','shaped']
 # The three related configurations have different markers and line styles.
 d.K['fedtwincast']=(FTC,'D',(0,(5.,1.65,1.1,1.65)),'FedTwinCast',FTC,'')
 d.K['low']=(FTC,'>',(0,(2.1,1.85)),'FTC-R4',FTC,'///')
 d.K['shaped']=(FTC,'o','-','FTC-R4+',FTC,'//')
 core=d.end
 def write(fig,label):
  assert label.startswith('evo_')
  if label in ('evo_plateau','evo_target90'):
   for a in fig.axes:
    sep=[v for v in a.lines if str(v.get_color()).lower()=='#91a1b0']
    assert len(sep)==1 and list(sep[0].get_ydata())==[1.5,1.5]
    sep[0].set_ydata([2.5,2.5])
  core(fig,'journal_'+label[4:])
 d.end=write
 for var in ('test_acc','test_f1','train_ce'):
  d.learner(var,'evo_'+var,paper=True,extra=True)
 d.commonrounds('plateau',extra=True)
 d.commonrounds('target',extra=True)
if __name__=='__main__':build()
