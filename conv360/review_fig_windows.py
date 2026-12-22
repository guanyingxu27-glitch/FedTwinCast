"""Matched 20--50 ms study. Strict comparisons are relative to the original at the same deadline."""
from review_figures import *
times=[20,25,30,40,50]
def deadlines():
 a=read('window_summary')
 f=canvas(2.41)
 labels=['(a) 1.5B','(b) 3B','(c) 1.5B','(d) 3B']
 for i,field in enumerate(['parameter_gain','task_degradation']):
  vmax=a.loc[a.method.isin([loc,FTC]),field].max()
  stop=100 if i==0 else max(4,np.ceil(vmax))
  for j,model in enumerate(X):
   t=2*i+j
   ax=panel(f,.081+i*.511+j*.211,.235,.181,.528,'y')
   for method,color,mark,sty in [(loc,T,'^','--'),(FTC,C,'o','-')]:
    u=a[(a.model==model)&(a.method==method)].sort_values('deadline')
    assert len(u)==5 and u.deadline.tolist()==times and u.n.eq(2592).all()
    ax.plot(times,u[field],marker=mark,color=color,ls=sty,ms=4,mew=.8,mfc=color if method==FTC else 'white')
   ax.set(xlim=(17.7,52.3),xticks=times,ylim=(-.05*stop,1.065*stop))
   ax.set_yticks(np.linspace(0,100,5)if i==0 else range(0,int(stop)+1,1 if stop<=5 else 2))
   if j:ax.tick_params(axis='y',labelleft=False,length=0)
   else:ax.set_ylabel('Client deliveries (%)')
   axis_label(ax,labels[t],1.026)
   ax.set_xlabel('Deadline (ms)')
 f.text(.279,.88,'Parameter error fell',fontsize=10,ha='center',fontweight='bold')
 f.text(.79,.88,'Accuracy fell',fontsize=10,ha='center',fontweight='bold')
 key(f,[marker(T,'^','Local projection',False,'--'),marker(C,'o','FedTwinCast')],2,1)
 export(f,'R43-Deadline')
def gap():
 z=read('window_contrasts')
 z=z[(z.task=='all')&(z.method==loc)]
 f=canvas(2.4)
 for j,(field,tit)in enumerate([('task_degradation','(a) Accuracy drop rate'),('tail_acc','(b) Bottom 10% accuracy'),('mean_client_f1','(c) Client macro-F1')]):
  ax=panel(f,.088+j*.33,.235,.244,.554,'y',zero=True)
  for q,rr in enumerate(X):
   w=z[(z.model==rr)&(z.outcome==field)].sort_values('deadline')
   assert w.deadline.tolist()==times
   xx=np.array(times)+(-.6 if q==0 else .6)
   ax.errorbar(xx,w['diff'],yerr=[np.maximum(0,w['diff']-w.low),np.maximum(0,w.high-w['diff'])],ms=4.0,mew=.88,color=C,lw=.94,elinewidth=.85,marker=['o','s'][q],
      linestyle='none',mfc=C if not q else 'white',capsize=1.8,zorder=3)
  ax.set_xticks(times);ax.set_xlim(17,53)
  ax.margins(y=.12)
  ax.set_xlabel('Deadline (ms)')
  if j==0:ax.set_ylabel('Difference (pp)')
  axis_label(ax,tit)
 key(f,[marker(C,'o','1.5B',True,'none'),marker(C,'s','3B',False,'none'),
   Line2D([],[],color=G,lw=.8,label='Equal scores for FedTwinCast and local projection')],3,.993)
 export(f,'R44-WindowGap')
if __name__=='__main__':deadlines();gap()
