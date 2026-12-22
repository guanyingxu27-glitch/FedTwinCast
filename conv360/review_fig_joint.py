"""Exploratory; the same validation locks as in panels R25 and R41."""
from review_figures import *
from review_fig_grid import panes
from review_fig_repeat import ticks_in
methods=[FTC,'low','shaped']
cohorts=['wider','repeat']
def aggregate():
 d=read('joint_intervals')
 u=d.loc[(d['head']=='multi')&(d.method=='shaped')]
 assert len(u)==36 and (u.lo<=u.gap+1e-10).all() and (u.hi>=u.gap-1e-10).all()
 f=canvas(2.41)
 for col,(m,t)in enumerate([('acc','(a) Accuracy gain (pp)'),('f1','(b) Macro-F1 gain (pp)'),('ce','(c) Loss reduction')]):
  a=panel(f,.158+.285*col,.132,.254,.615,zero=True)
  axis_label(a,t);rows(a,labels,col==0)
  part=u[u.metric==m];lim=panes([part.lo,part.hi])
  for j,b in enumerate(cohorts):
   v=aligned(part[part.panel==b])
   band(a,v.gap,np.arange(6)+(j-.5)*.39,v.lo,v.hi,C,['s','o'][j],j==1)
  a.set_xlim(*lim);ticks_in(a,4)
  for y in [1.5,3.5]:a.axhline(y,color=L,lw=.63)
 key(f,[marker(C,'s','Initial seeds',False,'none'),marker(C,'o','New seeds',True,'none')],2,.997)
 export(f,'R45-ThreeMetrics')
def paired():
 d=read('joint_seed');u=d[d['head']=='multi']
 assert len(u)==288
 f=canvas(2.42)
 for no,m in enumerate(methods):
  a=panel(f,.158+no*.285,.155,.254,.584)
  a.grid(False);rows(a,labels,no==0)
  a.set_xlim(-.56,11.56);a.set_xticks([2.5,8.5],['Initial','New']);a.tick_params(axis='x',length=0,pad=3.5)
  axis_label(a,name_of(m))
  a.axvline(5.5,color=G,lw=.75,zorder=1)
  for j in range(5):a.axhline(j+.5,color=L,lw=.55,ls='--' if j%2==0 else '-')
  for b,k in enumerate(cohorts):
   h=u.loc[(u.method==m)&(u.panel==k)];assert len(h)==36
   for i,seed in enumerate(sorted(h.seed.unique())):
    p=aligned(h[h.seed==seed]);x=i+6*b
    for row,(one,two) in enumerate(zip(p.joint,p.jointB)):
     assert 0<=two<=one<=1
     if one:a.plot(x,row,'o',color=C,mec=C,mfc=(C if two else 'white'),ms=5.0,mew=.94)
     else:a.plot([x-.18,x+.18],[row,row],lw=1.1,color=G,solid_capstyle='round')
 key(f,[marker(C,'o','Six baselines and Full B',True,'none'),marker(C,'o','Six baselines only',False,'none'),marker(G,'_','No joint lead',True,'none')],3,.995)
 export(f,'R46-SeedPairs')
if __name__=='__main__':aggregate();paired()
