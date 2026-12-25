if not __debug__:raise SystemExit('Run with assertions enabled')
from charts import *
def plot():
 data=csv('reception_loss',dtype={'gap':str})
 f,axes=fig(2,2,3.85)
 f.subplots_adjust(left=.175,right=.973,top=.897,bottom=.121,hspace=.851,wspace=.225)
 rows=tasks+['all'];tags=titles+['Pooled']
 for r,sz in enumerate(sizes):
  x=data[(data.vs==lp)&(data.gap=='3+')&(data.model==sz)].set_index('task').loc[rows]
  assert len(x)==4 and x.loc['all','requests']==x.iloc[:3].requests.sum()
  for j,(key,factor,name)in enumerate([('per_million',1.0,'Errors avoided / million'),('ce_reduction',1000.,'CE reduction (×10⁻³)')]):
   a=axes[r,j];grid(a,'x');zero(a,True)
   panel='('+string.ascii_lowercase[2*r+j]+')  '+['1.5B','3B'][r]+'  ·  '+['Classification error','Cross-entropy'][j]
   a.set_title(panel,pad=5)
   a.axhspan(-.5,.5,fc=HL,zorder=0)
   a.set(ylim=(-.53,3.56),yticks=range(4),yticklabels=tags[::-1]if j==0 else [],xlabel=name)
   a.tick_params(axis='y',length=0,pad=4.2)
   for l,task in enumerate(rows):
    g=x.loc[task]; y=3-l
    lo,hi,mid=np.array([g[key+'_lo'],g[key+'_hi'],g[key]])*factor
    a.plot([lo,hi],[y,y],color=A,lw=1.12,solid_capstyle='butt',zorder=2.1)
    a.vlines([lo,hi],y-.113,y+.113,color=A,lw=.88,zorder=2.3)
    a.scatter(mid,y,s=23 if task=='all'else 18,marker='D'if task=='all'else'o',c=A,edgecolors='white',linewidth=.6,zorder=3)
   a.margins(x=.08)
   a.xaxis.set_major_locator(tk.MaxNLocator(nbins=5,min_n_ticks=3,steps=[1,2,2.5,5,10]))
   a.xaxis.set_major_formatter(tk.FuncFormatter(lambda v,k:('0' if v==0 else f'{v:g}'.replace('-','−'))))
 flush(f,'08-recovery-loss')
if __name__=='__main__':plot()
