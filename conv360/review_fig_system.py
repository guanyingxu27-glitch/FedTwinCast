"""System processing and cost, distinguishing the peak ACK, total feedback and full cost."""
from review_figures import *
from matplotlib.colors import ListedColormap
Ns=[12,24,48,96]
def capacity():
 d=read('service_summary').query("family=='gnb'")
 f=canvas(2.34)
 caps=[64,96,128,192,256]
 for j,(col,label)in enumerate([('no_prepay','(a) Misses without prepayment'),('max_paid','(b) Maximum prepaid bytes')]):
  a=f.add_axes([.078+j*.496,.223,.406,.645]);d0=d.pivot(index='n',columns='cap',values=col).loc[Ns,caps]
  a.set_xlim(-.5,4.5);a.set_ylim(3.5,-.5)
  for i,n in enumerate(Ns):
   for k,b in enumerate(caps):
    v=d0.loc[n,b]
    if n*10>8*b:
     a.add_patch(plt.Rectangle((k-.5,i-.5),1,1,fc='#F7F8F9',ec=L,hatch='////',lw=0))
     a.text(k,i,'n/a',ha='center',va='center',color=S,fontsize=9.8)
    else:
     z=v if j else 345-v
     weight=(z/(351 if j else 345))**.65
     col=C if j else R
     a.add_patch(plt.Rectangle((k-.5,i-.5),1,1,facecolor=col,lw=0,alpha=.04+.88*weight))
     a.text(k,i,str(round(z)),ha='center',va='center',color='white'if weight>(.77 if j==0 else .63) else '#132C46',weight='bold'if z else 'normal',fontsize=10.3)
  for x in [.5,1.5,2.5,3.5]:a.axvline(x,color='white',lw=.88)
  for y in [.5,1.5,2.5]:a.axhline(y,color='white',lw=.88)
  a.set_xticks(range(5),caps);a.set_yticks(range(4),Ns)
  if j==0:a.set_ylabel('Clients')
  a.set_xlabel('ACK payload limit (B)');axis_label(a,label)
 export(f,'R11-Feasibility')
 f=canvas(2.38)
 x=np.arange(5);rates=[0,5,10,20,30];order=['iid'+str(i)for i in rates]
 z=read('ack_economics').set_index('family').loc[order]
 a=panel(f,.083,.223,.382,.578,'y')
 for m,(v,col)in enumerate([(z.peak_unpaid,R),(z.peak_pre,C)]):
  a.bar(x-.166+m*.332,v,.30,fc=col if m else'white',ec=col,lw=.82,hatch=None if m else'////')
 a.axhline(128,lw=.95,ls=':',color=S)
 a.set_ylim(0,626);a.set_yticks([0,128,256,384,512])
 a.set_xlabel('Loss probability (%)');a.set_xticks(x,rates)
 a.set_ylabel('Peak payload (B)');axis_label(a,'(a) Confirmation')
 a=panel(f,.575,.223,.397,.578,'y',True)
 dy=z.gain_B.to_numpy()
 for j,v in enumerate(dy):
  a.bar(j,v,.57,color=C if v>=0 else 'white',ec=C,hatch=None if v>=0 else '////')
  a.text(j,v+(6 if v>=0 else -6),f'{v:+.1f}',ha='center',va='bottom' if v>=0 else 'top',fontsize=8.4,color=C)
 a.set_ylim(-83,330);a.set_yticks([-50,0,100,200,300])
 a.set_xlabel('Loss probability (%)');a.set_xticks(x,rates)
 a.set_ylabel('Bytes saved per 24 versions');axis_label(a,'(b) Relative to raw bitmaps')
 key(f,[Patch(fc='white',ec=R,hatch='////',label='No prepayment'),Patch(fc=C,ec=C,label='FedTwinCast'),Line2D([],[],ls=':',lw=.9,color=S,label='128 B limit')],3,.995)
 export(f,'R12-Loss')
def scale_axes(a):
 a.set_xscale('log',base=2);a.set_xticks(Ns,Ns);a.minorticks_off()
 a.set_xlim(10.8,106);a.set_xlabel('Clients')
def loop():
 f=canvas(2.42);d=read('loop_comparison')
 for i,(v,title)in enumerate([('avg','(a) Mean'),('p95','(b) 95th percentile')]):
  a=panel(f,.092+i*.485,.21,.383,.584,'y')
  for j,(k,col,mk) in enumerate([('base',C,'o'),('mpz',T,'s')]):
   z=d.query("implementation==@k").sort_values('n')
   a.plot(z.n,z[v],marker=mk,ms=4.2,color=col,mfc=col if not j else 'white',ls=['-','--'][j])
  a.set_yscale('log');a.set_ylim(.5,1000);scale_axes(a)
  a.set_yticks([1,10,100,1000],[1,10,100,'1,000'])
  a.set_ylabel('Local recovery (ms)');axis_label(a,title)
 key(f,[marker(C,'o','Reference arithmetic'),marker(T,'s','GMP arithmetic',False,'--')],2,1.)
 export(f,'R13-Loop')
def cycles():
 d=read('cycles')
 f=canvas(2.37)
 for j,(v,capt) in enumerate([('switch','(a) First decision after ACK'),('later','(b) Later decisions')]):
  a=panel(f,.085+j*.49,.214,.393,.588,'y')
  u=d[d.phase==v]
  a.axvline(1000,color=R,lw=1,ls=':')
  for i,sz in enumerate(X):
   x=np.sort(u[u.model==sz].cycle_ms.values);y=np.arange(1,len(x)+1)*100/len(x)
   a.step(x,y,where='post',color=C,ls='-' if i==0 else'--',lw=1.15,marker='os'[i],ms=3.5,mfc=C if i==0 else 'white',markevery=max(len(x)//6,1))
  a.set_ylim(-2,104);a.set_yticks([0,25,50,75,100]);a.set_xlim(250,1160)
  a.set_xticks([300,500,700,900,1000,1150],['300','500','700','900','1,000','1,150'])
  a.set_xlabel('Trace plus processing time (ms)');a.set_ylabel('Cumulative fraction (%)')
  axis_label(a,capt)
 key(f,[marker(C,'o','1.5B'),marker(C,'s','3B',False,'--'),Line2D([],[],ls=':',color=R,label='1 s spacing')],3,1.)
 export(f,'R14-Cycle')
def service_size():
 f=canvas(2.46);df=read('scale_pooled')
 for i,(metric,title,ylabel)in enumerate([('median','Median','Time (ms)'),('p95','95th percentile','Time (ms)'),('rss_max','Peak RSS','Memory (MiB)')]):
  a=panel(f,.082+i*.331,.210,.239,.585,'y')
  for phase,mod,col,mk,sty in [('rebuild','base',S,'^',':'),('steady','base',C,'o','-'),('steady','tile',T,'s','--')]:
   if i==2 and phase=='rebuild':continue
   z=df[(df.phase==phase)&(df.variant==mod)].sort_values('n')
   a.plot(z.n,z[metric],marker=mk,color=col,ms=4.0,mfc=col if col==C else'white',ls=sty)
  if i<2:
   a.set_yscale('log')
   a.set_ylim(80,6500);a.set_yticks([100,300,1000,3000],['100','300','1,000','3,000'])
  else:a.set_ylim(0,835);a.set_yticks([0,200,400,600,800])
  scale_axes(a);a.set_ylabel(ylabel)
  axis_label(a,'('+chr(97+i)+') '+title)
 key(f,[marker(S,'^','Rebuild',False,':'),marker(C,'o','Steady state'),marker(T,'s','Steady state, batches of 8',False,'--')],3,.993)
 export(f,'R15-Processing')
 f=canvas(2.37);data=read('scale_scans_pooled')
 for j,(field,title,yl)in enumerate([('enum_ms','Mask enumeration','Median time (ms)'),('tile_MiB','Block workspace','One work array (MiB)')]):
  a=panel(f,.092+.487*j,.222,.394,.584,'y')
  for i,n in enumerate(Ns):
   u=data[data.n==n].sort_values('k')
   col=C
   a.plot(u.k,u[field],ls=[':', '-', '--','-.'][i],marker=['^','o','s','D'][i],lw=1,ms=4.4,color=col,mfc=C if i==1 else'white')
  a.set_yscale('log')
  if j==0:a.set_ylim(.009,300);a.set_yticks([.01,.1,1,10,100],['0.01','0.1','1','10','100'])
  else:a.set_ylim(.003,20);a.set_yticks([.01,.1,1,10],['0.01','0.1','1','10'])
  a.minorticks_off();a.set_xticks([4,8,10,12,16]);a.set_xlim(3.4,16.6);a.set_xlabel('Packets');a.set_ylabel(yl)
  axis_label(a,'('+chr(97+j)+') '+title)
 key(f,[marker(C,'^','12 clients',False,':'),marker(C,'o','24 clients'),marker(C,'s','48 clients',False,'--'),marker(C,'D','96 clients',False,'-.')],4,1.)
 export(f,'R16-Masks')
if __name__=='__main__':
 capacity();loop();service_size()
 if (TABLE/'review/cycles.csv').exists():cycles()
