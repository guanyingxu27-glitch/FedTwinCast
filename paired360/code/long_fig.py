if not __debug__:raise SystemExit('Run with assertions enabled')
import charts as ch
from charts import *
def timeline():
 x=pd.read_csv(tab/'by_version.csv.gz').sort_values('t')
 f,ax=fig(2,3,3.87)
 f.subplots_adjust(left=.105,right=.985,top=.877,bottom=.116,hspace=.57,wspace=.37)
 key(f,[line('FedTwinCast (1.5B)',A,'o'),line('FedTwinCast (3B)',A,'s','--',True)],top=1)
 for r,control in enumerate([sg,lp]):
  for j,task in enumerate(tasks):
   a=ax[r,j];grid(a);zero(a)
   a.set_title('('+string.ascii_lowercase[3*r+j]+') '+titles[j])
   a.axvline(13.5,color=G,ls=':',lw=.62)
   for i,model in enumerate(sizes):
    df=x[(x.method==control)&(x.model==model)&(x.task==task)].sort_values('t')
    assert len(df)==360
    data=df.net.cumsum()
    a.plot(df.t,data,c=A,lw=.94,ls=['-','--'][i],marker=['o','s'][i],markevery=[59,119,179,239,299,359],mfc=A if i==0 else 'white',mec=A,ms=3,mew=.78,zorder=2.2)
   a.set(xlim=(-3,368),xticks=[1,90,180,270,360])
   if r==1:a.set_xlabel('Training round')
   if not j:a.set_ylabel(['Cum. gain vs. Single','Cum. gain vs. Local proj.'][r])
   tick(a,4,True);a.margins(y=.15)
 flush(f,'02-net-errors')
def forest():
 x=csv('effects')
 f,ax=fig(2,3,4.20)
 f.subplots_adjust(left=.207,right=.98,top=.852,bottom=.11,hspace=.75,wspace=.22)
 labels=['1.5B  '+title for title in titles]+['3B  '+title for title in titles]+['Mean']
 coords=[(sz,t)for sz in sizes for t in tasks]+[('all','all')]
 key(f,[line('Seed intervals',A,'o'),line('Seeds and links',G,'','-')])
 for r,(control,tag) in enumerate([(sg,'Single'),(lp,'Local projection')]):
  f.text(.59,[.908,.445][r],'FedTwinCast vs. '+tag,fontsize=10.3,weight='bold',ha='center',va='center')
  for j,(col,name,scale) in enumerate([('avoided_pm','Errors avoided / million',1),('drop_pp','Drop rate reduction (pp)',1),('nll','CE reduction (×10⁻⁶)',1e6)]):
   a=ax[r,j];grid(a,'x');zero(a,True)
   a.axhspan(-.5,.5,fc=HL,zorder=0)
   a.axhline(3.5,lw=.55,color=GRID,zorder=.2)
   a.set(ylim=(-.56,6.58),yticks=np.arange(7),yticklabels=list(reversed(labels)) if j==0 else [],xlabel=name)
   a.tick_params(axis='y',length=0,pad=5)
   for k,(model,task) in enumerate(coords):
    h=x[x.window.eq('full')&x.vs.eq(control)&x.model.eq(model)&x.task.eq(task)&x.outcome.eq(col)]
    assert len(h)==1
    v=h.iloc[0];y=6-k
    a.plot(np.array([v.joint_lo,v.joint_hi])*scale,[y,y],color='#92A1B2',lw=2.4,zorder=2,solid_capstyle='butt')
    a.plot(np.array([v.lo,v.hi])*scale,[y,y],color=A,lw=1.02,zorder=2.5)
    for q in [v.lo,v.hi]:
     a.vlines(q*scale,y-.125,y+.125,color=A,lw=.83)
    a.scatter(v.estimate*scale,y,c=A,s=(18 if k==6 else 13),marker=('D' if k==6 else 'o'),edgecolor='white',lw=.4,zorder=3)
   a.xaxis.set_major_locator(tk.MaxNLocator(nbins=4,min_n_ticks=3));a.margins(x=.15)
   lim=max(abs(i)for i in a.get_xlim())
   if lim<.01:
    a.xaxis.set_major_formatter(tk.FuncFormatter(lambda v,j:('0'if not v else ('%.3g'%v).replace('-','−'))))
 flush(f,'03-paired-intervals')
def groups():
 ci=csv('wire_ci')
 runs=csv('radio_links')
 x=csv('wire_groups')
 order=['lt25','25to50','50to75','ge75'];cl=['<25','25–50','50–75','≥75']
 f,ax=fig(1,3,2.52);f.subplots_adjust(left=.088,right=.986,top=.808,bottom=.235,wspace=.43)
 key(f,[line(ft,A,'o'),line('Local projection',L,'s','--',True),line('Paired difference',A,'D')])
 t=x[x.window.eq('full')&x.vs.eq(lp)].set_index('level').loc[order]
 for j,(m,title) in enumerate([('dec','(a) Accuracy drops'),('drop','(b) Lost correct answers'),('net','(c) Net errors avoided')]):
  a=ax[0,j];grid(a);ix=np.arange(4)
  a.set(xlim=(-.42,3.42),xticks=ix,xticklabels=cl,xlabel='Missed packets (%)')
  a.tick_params(axis='x',labelsize=8,pad=2)
  a.set_title(title,fontsize=9.35)
  if j<2:
   for tag,marker,col,ls in [('other','s',L,'--'),('ftc','o',A,'-')]:
    ys=t[tag+'_'+m].values
    pts=100*ys/t.exposures.values if j==0 else 1e6*ys/t.requests.values
    a.plot(ix,pts,color=col,ls=ls,marker=marker,ms=4,mfc='white' if tag=='other'else col)
   a.set_ylim(0,a.get_ylim()[1]*1.09)
   a.set_ylabel(['Client-rounds (%)','Per million replays'][j]);tick(a,4)
  else:
   g=ci[ci.window.eq('full')&ci.vs.eq(lp)&ci.outcome.eq('pm')].set_index('level').loc[order]
   zero(a)
   for i,(_,v)in enumerate(g.iterrows()):
    a.plot([i,i],[v.joint_lo,v.joint_hi],color='#99ABBC',lw=3.1,zorder=2,solid_capstyle='butt')
    a.plot([i,i],[v.lo,v.hi],color=A,lw=1.25,zorder=2.5)
    for q in [v.lo,v.hi]:a.hlines(q,i-.09,i+.09,color=A,lw=.88)
    a.scatter(i,v.estimate,marker='D',s=18,c=A,edgecolor='white',lw=.35,zorder=3.0)
   a.set_ylabel('Per million replays');tick(a,4);a.margins(y=.17)
 flush(f,'04-link-conditions')
if __name__=='__main__':
 if '--test' in sys.argv:
  tab=root/'work/diagnostics';figdir=root/'work/figures';figdir.mkdir(exist_ok=True)
  ch.figdir=figdir;ch.tab=tab
 if 'timeline'in sys.argv:timeline()
 if 'forest'in sys.argv:forest()
 if 'groups'in sys.argv:groups()
