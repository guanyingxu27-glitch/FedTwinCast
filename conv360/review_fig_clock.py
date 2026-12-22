"""Serial time, paired optimizer/barrier observations and device allocations."""
from review_fig_cost import *
from matplotlib.ticker import MaxNLocator, FixedLocator
def resources():
 d=read('elapsed_curves').loc[lambda frame:frame['round'].eq(360)];assert len(d)==360
 f=canvas(2.89);y=np.arange(10)
 names=['Fit + delivery','With evaluation','GPU allocations']
 for j,(m,u,unit)in enumerate([('fit_s',1,'Time (s)'),('elapsed_s',1,'Time (s)'),('peak_B',2**30,'Peak (GiB)')]):
  a=panel(f,.163+j*.281,.155,.239,.668)
  rows(a,display,j==0);highlight(a)
  for i,q in enumerate(X):
   v=d[d.model==q].groupby('method')[m].agg(['median','min','max']).loc[compare]/u
   for l,r,c in [(0,7,S),(7,10,C)]:
    z=v.iloc[l:r]
    band(a,z['median'],y[l:r]+(i-.5)*.375,z['min'],z['max'],c,['o','s'][i],i==0)
  top=(d[m]/u).max()
  a.set_xlim(0,1.088*top)
  marks=MaxNLocator(nbins=4,steps=[1,1.5,2,2.5,3,4,5,8,10]).tick_values(0,1.088*top)
  a.xaxis.set_major_locator(FixedLocator(marks[(marks>=0)&(marks<=1.088*top)]))
  assert a.get_xlim()[1]>top>0 and np.isclose(a.get_xlim()[1]/top,1.088)
  if m=='peak_B':assert 0<top<100
  a.set_xlabel(unit);axis_label(a,names[j],1.027)
  a.axhline(6.5,lw=.65,color=L)
 key(f,[marker(S,'o','1.5B',True,'none'),marker(S,'s','3B',False,'none'),marker(C,'o','FTC family',True,'none')],3,.999)
 export(f,'R32-Resources')
if __name__=='__main__':series('accuracy','elapsed_s','R31-Time');resources()
