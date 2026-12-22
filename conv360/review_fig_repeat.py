"""Held training seeds with a fixed, previously selected step per head and method."""
from review_figures import *
from review_fig_grid import panes
import matplotlib.ticker as mt
def ticks_in(ax,n):
 lo,hi=ax.get_xlim()
 u=mt.MaxNLocator(nbins=n,steps=[1,2,2.5,5,10]).tick_values(lo,hi)
 ax.xaxis.set_major_locator(mt.FixedLocator(u[(u>=lo)&(u<=hi)]))
def check():
 s=read('repeat_primary_seeds').sort_values('seed')
 u=one(read('repeat_primary'))
 assert np.allclose(s.interaction,s.multi-s.single) and len(s)==6
 assert abs(s.interaction.mean()-u.interaction)<1.e-10
 f=canvas(2.58)
 a=panel(f,.087,.195,.423,.583,zero=True)
 b=panel(f,.566,.195,.411,.583,zero=True)
 x0=s.single.to_numpy();x1=s.multi.to_numpy()
 lab=list(s.seed.astype(str))
 for ax,title in [(a,'(a) Gap to the validation winner'),(b,'(b) Difference in gaps')]:
  axis_label(ax,title)
  rows(ax,lab+['Mean'],ax==a)
  ax.axhline(5.5,color=G,lw=.55)
 for i in range(6):
  a.plot([x0[i],x1[i]],[i,i],lw=.87,c=G)
  a.plot(x0[i],i,'s',ms=4.6,color=C,mfc='white',mew=.87)
  a.plot(x1[i],i,'o',ms=4.6,color=C,mfc=C,mew=.87)
 band(a,np.atleast_1d(u.single),[5.84],np.atleast_1d(u.single_lo),np.atleast_1d(u.single_hi),C,'s',False)
 band(a,np.atleast_1d(u.multi),[6.16],np.atleast_1d(u.multi_lo),np.atleast_1d(u.multi_hi),C,'o',True)
 a.set_xlim(*panes([x0,x1,[u.single_lo,u.single_hi,u.multi_lo,u.multi_hi]]))
 a.set_xlabel('FTC-R4+ accuracy gap (pp)')
 a.set_ylabel('Training seed')
 po=s.interaction.to_numpy()
 b.hlines(np.arange(6),np.zeros(6),po,color=L,lw=1.85)
 b.plot(po,np.arange(6),'D',color=C,ms=4.15)
 band(b,np.atleast_1d(u.interaction),[6],np.atleast_1d(u.interaction_lo),np.atleast_1d(u.interaction_hi),C,'D')
 b.set_xlim(*panes([po,[u.interaction_lo,u.interaction_hi]]))
 b.set_xlabel('Multi-view minus standard (pp)')
 key(f,[marker(C,'s','Standard',False,'none'),marker(C,'o','Multi-view',True,'none'),marker(C,'D','Paired difference',True,'none')],3,.996)
 for ax in [a,b]:ticks_in(ax,5)
 export(f,'R41-Confirmation')
def anchors():
 a1=read('repeat_comparisons')
 a1=a1[(a1['head']=='multi')&(a1.metric=='acc')].copy()
 f=canvas(2.47)
 lim=panes([a1[k]for k in ['gap_lo','gap_hi','validation_gap_lo','validation_gap_hi']])
 for j,m in enumerate([FTC,'low','shaped']):
  a=panel(f,.157+.285*j,.192,.255,.581,zero=True)
  axis_label(a,name_of(m));rows(a,labels,not j)
  t=aligned(a1[a1.method==m])
  for k,field in enumerate(['validation_gap','gap']):
   band(a,t[field],np.arange(6)+(k-.5)*.39,t[field+'_lo'],t[field+'_hi'],C,['o','s'][k],k==0)
  a.set_xlim(*lim)
  ticks_in(a,4)
  for at in [1.5,3.5]:a.axhline(at,color=L,lw=.63)
 key(f,[marker(C,'o','Prior validation winner',True,'none'),marker(C,'s','Highest test mean',False,'none')],2,.993)
 f.text(.566,.025,'Accuracy relative to the external baseline (pp)',fontsize=9.2,ha='center')
 export(f,'R42-Peer')
if __name__=='__main__':check();anchors()
