"""Fixed split diagnostics. Omission ranges are not statistical confidence limits."""
from impact import *
def diagnoses():
 def uploader(name,x,t):
  f='dual_validation';r=one(f,model=x,task=t)
  return f,'dual',r,[name,name+'_lo',name+'_hi'],'screen','fixed one-frame'
 orchard('mode_validation',['reduction','acc_diff','ce_diff'],['Error reduction (%)','Accuracy (pp)','Cross-entropy'],uploader,
         'Adaptive vs. fixed upload: relative coding error reduction and validation score changes',2.08,False)
 def leave(m,x,t):
  f='seed_conditional'
  r=one(f,source='strong',variant=m,comparison='augmented',model=x,task=t,metric='acc')
  return f,m,r,['effect','min_without','max_without'],'leave',r['peer']
 orchard('leave_one',['fedtwincast','low','shaped'],['FedTwinCast','FTC-R4','FTC-R4+'],leave,
         'Accuracy margin (pp): six-seed mean and range after omitting each seed',2.06)
def repeat():
 def compare(name,x,t):
  if name=='primary':
   f='strong_envelope';r=one(f,model=x,task=t,variant='shaped',comparison='six')
   return f,'shaped',r,['margin','lower','upper'],'central',r['reference']
  f='fresh_envelope';r=one(f,model=x,task=t,scope=name)
  return f,'shaped',r,['margin','lower','upper'],'central',r['ref']
 orchard('fresh_comparison',['primary','six','all'],['Initial seeds','New seeds','New + controls'],compare,
          'FTC-R4+ accuracy relative to the strongest comparator (percentage points)',2.06)
if __name__=='__main__':
 for opt in sys.argv[1:]:
  if opt=='replicate':repeat()
  elif opt=='validation':diagnoses()
  else:raise ValueError(opt)
