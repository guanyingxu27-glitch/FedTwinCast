if not __debug__:raise SystemExit('Run with assertions enabled')
from charts import *
def limits():
 d=pd.read_csv(tab/'capacity_by_request.csv.gz')
 a=d[d.n.eq(24)&d.payload.eq(128)]
 g=a.groupby('tau');x=np.arange(1,360)
 size=csv('capacity_summary')
 strict=size[size.scope=='fixed budget'].set_index('n')
 f,u=fig(1,3,2.39);u=u[0]
 f.subplots_adjust(left=.085,right=.986,wspace=.41,top=.86,bottom=.22)
 ax=u[0];grid(ax)
 tax=g.old_no_prepay.median()
 ax.fill_between(x,g.old_no_prepay.quantile(.25).to_numpy(),g.old_no_prepay.quantile(.75).to_numpy(),color='#E9EDF0')
 ax.plot(x,tax,ls='--',color=G,label='No prepayment')
 ax.plot(x,g['tail'].median(),color=A,lw=1.4,label='FedTwinCast')
 ax.axhline(98,ls=':',color=R,lw=.78)
 ax.text(346,84,'98 B',ha='right',va='top',color=R,size=8.4)
 ax.set(xlim=(1,359),xticks=[1,90,180,270,359],xlabel='Request round',ylabel='History at switch (B)',ylim=(-6,397))
 ax.set_yticks([0,100,200,300]);ax.legend(loc='upper left',fontsize=8.2,handlelength=1.65,handletextpad=.35,borderaxespad=.32,frameon=False)
 ax.set_title('(a) 24 clients')
 ax=u[1];grid(ax)
 for k,n,col,dash in [(0,24,G,'--'),(1,25,O,'-.'),(2,26,L,':')]:
  y=d[d.n.eq(n)&d.payload.eq(strict.loc[n,'ACK_available_B'])].groupby('tau').no_prepay.sum()
  ax.step(y.index,y,where='post',color=col,ls=dash,lw=1.3,label=str(n)+' clients')
 ax.axhline(15,color=A,lw=1.2)
 ax.text(350,14.43,'FedTwinCast',size=8.4,ha='right',va='top',color=A)
 ax.set(xlim=(1,359),xticks=[1,90,180,270,359],ylim=(-.65,15.92),yticks=[0,5,10,15],xlabel='Request round',ylabel='Feasible link sets')
 ax.legend(loc='upper right',fontsize=8.15,handlelength=1.8,handletextpad=.34,bbox_to_anchor=(1.03,.83),labelspacing=.13,borderaxespad=.3,frameon=False)
 ax.set_title('(b) No prepayment')
 ax=u[2];grid(ax)
 r=np.arange(22,29);free=9584-8432-40-41*r-np.ceil(10*r/8)
 sel=free>=0
 ax.bar(r[sel],free[sel],width=.61,color='#BCD2ED',edgecolor=A,lw=.9)
 ax.bar(r[~sel],free[~sel],width=.61,color='white',edgecolor=R,hatch='////',lw=.92)
 for x0,h in zip(r,free):
  ax.text(x0,h+(6 if h>0 else -7),str(int(h)),ha='center',va='bottom' if h>0 else 'top',fontsize=8.15,color=A if h>0 else R)
 zero(ax);ax.set(xticks=r,ylim=(-114,229),ylabel='Residual budget (B)',xlabel='Number of clients',yticks=[-100,0,100,200])
 ax.set_title('(c) 9,584 B per round')
 flush(f,'05-delivery-budget')
def timing():
 d=csv('server_cells')
 d=d[(d['mode']=='solo')&d.task.eq('massive')&d.t.isin([14,60,180,360])]
 z=csv('switch_sweep')
 f,u=fig(1,3,2.51);u=u[0]
 f.subplots_adjust(left=.095,right=.987,wspace=.43,top=.864,bottom=.215)
 a=u[0];grid(a)
 for col,color,mark,label,ls in [('on_switch_ms',A,'o','On switch','-'),('steady_ms',G,'s','In sync','--')]:
  o=z.groupby('t')[col]
  a.fill_between(o.median().index,o.quantile(.25).to_numpy()/1000,o.quantile(.75).to_numpy()/1000,color=color,alpha=.15,edgecolor='none')
  a.plot(o.median().index,o.median()/1000,ls=ls,c=color,marker=mark,ms=3.5,label=label,mfc=color if ls=='-' else 'white')
 a.set(xticks=[14,90,180,270,360],xlim=(1,373),xlabel='Decision round',ylabel='Processing time (s)')
 a.set_ylim(0,a.get_ylim()[1]*1.04)
 a.axhline(1,color=R,ls=':',lw=.84);a.legend(frameon=False,fontsize=8.3,loc='upper left',handlelength=1.9,handletextpad=.4)
 a.set_title('(a) State availability')
 a=u[1];grid(a)
 for k,col,color,mark,label,ls in [(0,'ftc_ms',A,'o',ft,'-'),(1,'single_ms',O,'^',sg,'--'),(2,'local_ms',L,'s','Local proj.','-.')]:
  q=d.groupby('n')[col]
  ix=np.arange(len(q))
  val=q.median()
  a.plot(ix,val,ls=ls,c=color,marker=mark,ms=3.5,label=label,mfc=color if k==0 else 'white')
  a.set_yscale('log')
 a.set_xticks(ix,labels=q.median().index);a.set(xlabel='Number of clients',ylabel='Processing time (ms)',ylim=(.98,4400),yticks=[1,10,100,1000],yticklabels=['1','10','100','1,000'])
 a.yaxis.set_minor_locator(tk.NullLocator())
 a.axhline(1000,color=R,ls=':',lw=.8)
 a.legend(frameon=False,fontsize=8.05,loc='center right',bbox_to_anchor=(1.005,.353),labelspacing=.18,handlelength=1.78,handletextpad=.3)
 a.set_title('(b) Scale stress test')
 a=u[2];grid(a);d=csv('receiver_cells')
 for k,col,color,mark,label,ls in [(1,'single_ms',O,'^',sg,'--'),(2,'local_ms',L,'s','Local proj.','-.'),(0,'ftc_ms',A,'o',ft,'-')]:
  q=d.groupby('packets')[col].median();assert len(q)>0
  a.plot(q.index,q,ls=ls,c=color,marker=mark,ms=[2.7,5.7,3.6][k],label=label,mfc=color if k==0 else 'white',mew=.83)
 a.set(xlim=(-.35,10.35),xticks=[0,2,4,6,8,10],xlabel='Received packets',ylabel='Receiver CPU time (ms)')
 tick(a,5);a.set_ylim(0,a.get_ylim()[1]*1.06)
 a.set_title('(c) Decoder only')
 flush(f,'06-processing-cost')
if __name__=='__main__':
 if 'limits' in sys.argv:limits()
 if 'timing' in sys.argv:timing()
