"""Curves and decisions for the fixed-input and frozen-allocation checks."""
from extended import *
### Additional display settings are local to this module.
def orchard(name,panels,cols,table,axisname,area=2.04,units=True):
 assert len(panels)==len(cols)
 f=figure(area)
 dx=5.82/len(panels)
 for j,(badge,txt) in enumerate(zip(panels,cols)):
  left=1.28+j*dx
  a=axis(f,left,left+dx-.185,.497,area-.264,grid='x')
  plain(a);lab(a,Y0,[label(v)for v in ORDER]if not j else ['']*6)
  a.set_title(prefix(j)+txt,fontsize=9.45,fontweight='bold',pad=2.1)
  a.set_ylim(-.55,6.55)
  for h in (1.75,4.25):a.axhline(h,c='#B8C5D1',lw=.5,zorder=1)
  a.axvline(0,c=BLACK,lw=.74,zorder=2)
  values=[0]
  for r,(x,t) in enumerate(ORDER):
   source,kn,row,keys,kind,peer=table(badge,x,t)
   h=Y0[r];mx,lo,hi=[float(row[k])for k in keys]
   point(prefix(j)[1],kn,source,row,mx,h,lo,hi,FTC,x+' '+t+' '+peer,keys[0],kind)
   values.extend([mx,lo,hi])
   a.hlines(h,lo,hi,lw=1.02,color=FTC,zorder=3)
   a.vlines([lo,hi],h-.11,h+.11,lw=.75,color=FTC,zorder=3)
   a.plot(mx,h,mfc=FTC if r%2 else 'white',mec=FTC,mew=.96,ls='',marker=mk[r%2],ms=3.57 if r%2 else 4.22,zorder=4)
  left0,right0=min(values),max(values)
  extend=max(right0-left0,.012)*.124
  a.set_xlim(left0-extend,right0+extend)
  a.xaxis.set_major_locator(MaxNLocator(nbins=3 if len(panels)==4 else 4,steps=[1,2,2.5,5,10]))
  a.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:fp(x) if units else f'{x:.3f}'.rstrip('0').rstrip('.').replace('-','\N{MINUS SIGN}')))
 textfig(f,4.06,.105,axisname,9.35)
 end(f,name)
def joint(strong):
 def get(code,x,t):
  if code in ('shared','new'):
   arm='fedtwincast' if code=='shared' else 'shaped'
   src='strong_envelope';w=one(src,model=x,task=t,variant=arm,comparison='augmented')
   return src,arm,w,['margin','lower','upper'],'central',w['reference']
  if code=='budget' and strong:
   src='transport_envelope'
   w=one(src,model=x,task=t)
   return src,'low',w,['margin','lower','upper'],'central',w['ref']
  src='augmented_cap_envelope' if code=='budget' else 'paired_'+code+'_envelope'
  method='low'if code=='budget'else 'fedtwincast'
  w=one(src,model=x,task=t,variant=method,scope='named')
  return src,method,w,['acc_margin','maxgap_lo','maxgap_hi'],'pair',w['acc_ref']
 orchard('frontier_stress' if strong else 'frontier_extended',['original','shared','new','budget'],
         ['Original head','Shared head','FTC-R4+','Byte cap'],get,
         'Accuracy relative to the strongest baseline (percentage points)',1.964)
def assigned():
 def get(code,x,t):
  if code=='base':
   src='strong_envelope';r=one(src,model=x,task=t,variant='shaped',comparison='six')
   peer=r['reference']
  else:
   src='skew_envelope';r=one(src,model=x,task=t,assignment=code,scope='six')
   peer=r['ref']
  return src,'shaped',r,['margin','lower','upper'],'central',peer
 orchard('class_partitions',['a10','base','a100'],['Concentration 0.10','Concentration 0.35','Concentration 1.00'],
         get,'Accuracy relative to the strongest baseline (percentage points)')
def factors(stat):
 def get(code,x,t):
  src='factorial_effects'
  r=one(src,model=x,task=t,before='F'+code,after='F111')
  assert r['axis']=={'011':'filter','101':'upload','110':'downlink'}[code]
  return src,'shaped',r,([stat,'cross_lo','cross_hi']if stat=='acc' else [stat,stat+'_lo',stat+'_hi']),'intervention',r['axis']
 orchard('switches_'+stat,['011','101','110'],['Server update','Two-packet upload','Ten-packet broadcast'],
         get,{'acc':'Paired change in test accuracy (percentage points)','ce':'Paired change in test cross-entropy'}[stat],2.061,stat=='acc')
def flows():
 src='evo_changes'
 f=figure(2.374)
 tint='#B1543C'
 sym=[(Line2D([],[],ls='',marker='o',mfc=FTC,mec=FTC,ms=4.32),'More correct'),
      (Line2D([],[],ls='',marker='^',mfc='white',mec=tint,ms=4.35),'Fewer correct')]
 legend(f,sym,3.92,2.244,fontsize=9.25,handle=1.07,sep=2.36)
 for j,(h,keys,name,xt) in enumerate([(1.29,['corrections','new_errors'],'Prediction changes','Predictions across six seeds'),
                                (4.299,['positive','negative'],'Changes by class','Classes present in the test split')]):
  a=axis(f,h,h+2.704,.474,1.899,grid='x');plain(a)
  a.set_title(prefix(j)+name,fontsize=9.58,fontweight='bold',pad=2.4)
  a.set_ylim(-.57,6.57)
  lab(a,Y0,[label(k) for k in ORDER] if not j else ['']*6)
  for s in (1.75,4.25):a.axhline(s,c='#B8C5D1',lw=.5,zorder=1)
  peak=0
  for r,(x,t) in enumerate(ORDER):
   w=one(src,variant='shaped',model=x,task=t,comparison='best')
   v=[int(w[k]) for k in keys]
   peak=max(peak,*v)
   a.plot(v,[Y0[r]]*2,c='#7F90A1',lw=.91,zorder=2)
   for b in range(2):
    co=(FTC,tint)[b]
    point(prefix(j)[1],('shaped','reversal')[b],src,w,v[b],Y0[r],'','',co,x+' '+t+' vs '+w['reference'],keys[b],'switches')
    a.plot(v[b],Y0[r],marker='^' if b else 'o',ls='',mec=co,mfc='white' if b else co,mew=.94,ms=4.1,zorder=3)
  a.set_xlim(0,peak*1.067)
  a.xaxis.set_major_locator(MaxNLocator(nbins=5,integer=True,steps=[1,2,5,10]))
  textfig(f,h+1.352,.097,xt,9.17)
 end(f,'changes_by_case')
if __name__=='__main__':
 for opt in sys.argv[1:]:
  if opt=='base':joint(False);flows()
  elif opt=='all':joint(True)
  elif opt=='skew':assigned()
  elif opt=='factor':
   for stat in ['acc','ce']:factors(stat)
  else:raise ValueError(opt)
