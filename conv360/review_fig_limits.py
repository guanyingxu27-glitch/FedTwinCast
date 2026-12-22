"""Sensitivity to unpriced switching and extra serial time, with exact breakpoints."""
from review_figures import *
def control():
 d=read('control_profiles');f=canvas(2.31)
 for k,lab in enumerate(['(a) Request after v12','(b) All 23 request times']):
  a=panel(f,.087+.49*k,.224,.386,.58,'y')
  y=d if k else d[d.tau==12]
  for tag,col,w,mark in [('gnb',C,'-','o'),('cell30',T,'--','s')]:
   v=np.sort(y[y.family==tag].difference_B.to_numpy())
   assert len(v)==(15 if tag=='gnb'else 6)*(23 if k else 1)and v.min()>0 and v.max()<550
   h=np.union1d(v,[0,550]);z=100*(1-np.searchsorted(v,h,side='right')/len(v))
   a.step(h,z,where='post',color=col,ls=w,lw=1.25)
   u=np.array([50,150,250,350,450])
   a.plot(u,100*(1-np.searchsorted(v,u,side='right')/len(v)),ls='none',mfc='white',mec=col,ms=3.7,marker=mark)
  a.set_xticks(np.arange(0,501,100));a.set_yticks([0,25,50,75,100]);a.set_ylim(-4,104);a.set_xlim(0,551)
  axis_label(a,lab);a.set_xlabel('Extra control bytes per switch')
  if not k:a.set_ylabel('Cases saving bytes (%)')
 key(f,[marker(C,'o','5G, 8 ms',False),marker(T,'s','CellReplay, 30 ms',False,'--')],2,.998)
 export(f,'R39-Switch')
def allowance():
 q=read('carry_delays')
 f=canvas(2.31)
 for k,phase in enumerate(['switch','later']):
  a=panel(f,.087+.49*k,.224,.386,.58,'y')
  for t,col,w,mark in zip(X,[C,C],['-','--'],['o','^']):
   r=q[(q.phase==phase)&(q.model==t)]
   v=np.sort(r.limit_ms.values)
   assert len(v)==(108 if not k else 1080)
   h=np.union1d(v,[0,600]);y=100*np.searchsorted(v,h,side='right')/len(v)
   a.step(h,y,where='post',color=col,ls=w,lw=1.22)
   u=np.arange(25,600,100)
   a.plot(u,100*np.searchsorted(v,u,side='right')/len(v),ls='none',mfc='white',mec=col,ms=3.75,marker=mark)
  a.set_xticks(np.arange(0,601,100));a.set_yticks([0,25,50,75,100]);a.set_ylim(-4,104);a.set_xlim(0,600)
  axis_label(a,['(a) First decision','(b) Ten following versions'][k]);a.set_xlabel('Added time per cycle (ms)')
  if not k:a.set_ylabel('Deadline misses (%)')
 key(f,[marker(C,'o','FedTwinCast, 1.5B',False),marker(C,'^','FedTwinCast, 3B',False,'--')],2,.998)
 export(f,'R40-Delay')
if __name__=='__main__':control();allowance()
