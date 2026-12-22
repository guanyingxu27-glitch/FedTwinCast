"""Traffic, accuracy and loss on the same traces, with no tuning or smoothing."""
from impact import *
K['shaped']=(FTC,'o','-','FTC-R4+',FTC,'//')
def against_budget(acc='acc'):
 f=figure(3.72)
 arms=P0+['sb16','shaped']
 def sty(n,i):
  a=marker(n)
  a.pop('markevery')
  a.update(ms=3.6,markeredgewidth=.75)
  if n=='shaped':
   a.update(markerfacecolor=FTC,zorder=5.1,lw=1.29,ms=3.7)
  if n=='sb16':
   a.update(c='#65471A',markeredgecolor='#65471A',markerfacecolor='#FBE7AF',ms=4.8,lw=0,zorder=6.)
  return a
 groups=[(Line2D([],[],**sty(m,0)),K[m][3] if m!='sb16' else 'Fed-SB (FP16)')for m in arms]
 legend(f,groups,3.78,3.52,fontsize=8.83,handle=1.85,cols=4,sep=1.59)
 for ti,t in enumerate(jobs):
  for xi,x in enumerate(MODELS):
   l=.678+ti*2.217;bot=1.795-1.316*xi;tx=ti+xi*3
   ax=axis(f,l,l+1.896,bot,bot+1.141)
   plain(ax)
   if not xi:ax.set_title(prefix(ti)+task_labels[ti],pad=3,fontsize=9.25,fontweight='bold')
   vals=[]
   for i,m in enumerate(arms):
    src='early_scores' if m=='sb16'else 'evo_curves'
    rr=query(src,model=x,task=t,method=m)
    if m=='sb16':rr=[q for q in rr if q['cohort']=='initial']
    field=acc if m=='sb16' else 'test_'+acc
    assert len(rr)==(1 if m=='sb16' else 66)
    motion=[];score=[]
    for row in rr:
     u=float(row['total'])/1e6;v=float(row[field])
     assert u>=1 and u<4000
     motion.append(u);score.append(v)
     point(prefix(tx)[1],m,src,row,u,v,'','',None,'Average traffic, MB','mb',field)
    vals.extend(score)
    x0=np.log10(motion);kw=sty(m,i)
    assert np.all(np.diff(x0)>0)
    if len(x0)>1:
     marks=(np.arange(5)+.58+.12*(i%3))/5.
     kw['markevery']=sorted(set([int(abs(x0-(x0[0]+a*(x0[-1]-x0[0]))).argmin()) for a in marks]+[len(x0)-1]))
    if m=='shaped':
     q=one('early_envelope',model=x,task=t,scope='six',cohort='initial')
     idx=next(k for k,e in enumerate(rr) if int(e['round'])==int(q['step']))
     assert abs(motion[idx]*1.e6-float(q['charge']))<1.e-6
     assert abs(score[idx]-float(q[acc]))<1.e-8
     ax.axvline(np.log10(float(q['cap'])/1.e6),ls=(0,(2.1,1.65)),lw=.73,color='#68788C',zorder=1.6)
     kw['markevery']=sorted(set(kw['markevery']+[idx]))
    ax.plot(x0,score,**kw)
   lo,hi=min(vals),max(vals)
   dx=(hi-lo)*.117
   ax.set_xlim(.09,3.678)
   a=[2,10,100,1000]
   ax.set_xticks(np.log10(a),['2','10','100','1000']if xi else ['']*4)
   ax.set_ylim(max(0,lo-dx),hi+dx)
   ax.yaxis.set_major_locator(MaxNLocator(nbins=4,steps=[1,1.5,2,2.5,4,5,10]))
   ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:fp(v)))
   if ti==0:textfig(f,.245,bot+.57,MLAB[xi],9.25,rotation=90,fontweight='bold')
 textfig(f,.08,1.716,{'acc':'Test accuracy (%)','ce':'Test cross-entropy'}[acc],9.5,rotation=90)
 textfig(f,3.83,.089,'Cumulative communication per run (MB, log scale)',9.52)
 end(f,'traffic_'+acc)
def threshold(both=False,narrow=False):
 def get(tag,x,t):
  arm='shaped'
  if tag=='at360':
   src='strong_envelope';q=one(src,model=x,task=t,variant='shaped',comparison='six')
   return src,arm,q,['margin','lower','upper'],'central',q['reference']
  if tag=='narrow':
   src='narrow_envelope';q=one(src,model=x,task=t)
  else:
   src='early_envelope';q=one(src,model=x,task=t,cohort='replicate' if tag=='new' else 'initial',scope='all' if tag=='ctrl' else 'six')
  return src,arm,q,['margin','lower','upper'],'central',q['ref']
 if narrow:
  tags=['initial','new','narrow'];labels=['240 vs. 360','New seeds','Equal byte cap']
 else:
  tags=['at360','initial','ctrl'];labels=['360 vs. 360','240 vs. 360','With controls']
 orchard('budget_repeat' if narrow else 'budget_delivery',tags,labels,get,
         'FTC-R4+ accuracy relative to the strongest comparator (percentage points)',2.13)
if __name__=='__main__':
 for z in sys.argv[1:]:
  if z=='profile':
   for metric in ['acc','ce']:against_budget(metric)
   threshold()
  elif z=='repeat':threshold(True,True)
  else:raise ValueError(z)
