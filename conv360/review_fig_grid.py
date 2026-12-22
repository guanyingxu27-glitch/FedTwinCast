"""Two fully crossed readouts. Validation choices are not changed by any test result."""
from review_figures import *
import matplotlib.ticker as mt
def readdata(k):
 t=read('grid_endpoints')
 a=t[(t.grid==k)&(t.metric=='acc')];assert len(a)==48
 return a
def panes(fields):
 low=min(min(v)for v in fields);high=max(max(v)for v in fields)
 lo=min(0,low);hi=max(0,high);pad=(hi-lo)*.11
 return lo-pad,hi+pad
def forest(d,pairs,titles,legend,out,w=2.53):
 f=canvas(w)
 handles=[]
 for i,choice in enumerate(pairs):
  handles.append(marker(C,['s','o'][i],legend[i],i==1,'none'))
 both=panes([d[k]for k in ('lead_lo','lead_hi')])
 for j,m in enumerate([FTC,'low','shaped']):
  a=panel(f,.158+.286*j,.184,.254,.587,zero=True);axis_label(a,name_of(m))
  rows(a,labels,j==0)
  for n,sel in enumerate(pairs):
   z=aligned(d[(d.method==m)&(d[titles]==sel)])
   band(a,z.lead,np.arange(6)+(n-.5)*.37,z.lead_lo,z.lead_hi,C,['s','o'][n],n==1)
  a.set_xlim(*both)
  ticks=np.arange(-4,2) if out=="R25-Grid" else mt.MaxNLocator(nbins=4,steps=[1,2,2.5,5,10]).tick_values(*both)
  a.xaxis.set_major_locator(mt.FixedLocator(ticks[(ticks>=both[0])&(ticks<=both[1])]))
  a.axhline(1.5,lw=.65,color=L);a.axhline(3.5,lw=.65,color=L)
 key(f,handles,2,.992)
 f.text(.563,.018,'Accuracy relative to the validation-selected baseline (pp)',ha='center',fontsize=9.3)
 export(f,out)
def grid():
 d=readdata(7)
 forest(d,['single','multi'],'head',['Standard readout','Multi-view readout'],'R25-Grid')
 p=pd.concat([d,readdata(3)])
 forest(p[p['head']=='multi'],[3,7],'grid',['Three learning rates','Seven learning rates'],'R26-Sensitivity')
if __name__=='__main__':grid()
