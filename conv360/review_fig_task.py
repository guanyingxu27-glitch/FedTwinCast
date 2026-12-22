"""Terminal-level application response, exposure, and trajectory diagnostics."""
from review_figures import *
def matched():
 q=read('support').query("method=='local_projection' and panel=='common'").set_index(['model','overlap'])
 f=canvas(2.25)
 for j,sz in enumerate(X):
  a=panel(f,.16+j*.43,.228,.382,.584)
  vals=q.loc[sz]
  names=['All deployed','Both changed','Local only']
  rows(a,names,j==0);a.axhspan(.52,1.48,fc=A,lw=0,zorder=0)
  a.set_xticks([0,10,20,30]);a.set_xlim(0,39)
  for i,group in enumerate(['all','both','other_only']):
   r=vals.loc[group]
   for m,(pct,color) in enumerate([(r.ref_pct,T),(r.ftc_pct,C)]):
    y=i+(m-.5)*.30
    a.barh(y,pct,.24,edgecolor=color,facecolor=(color if m else 'white'),hatch=None if m else '////',lw=.76)
    a.text(pct+.75,y,f'{pct:.2f}',ha='left',va='center',fontsize=8.5,color=color)
  a.set_xlabel('Accuracy drops (%)')
  axis_label(a,'('+chr(97+j)+') '+sizes[j])
 key(f,[Patch(facecolor='white',edgecolor=T,hatch='////',label='Local projection'),Patch(facecolor=C,edgecolor=C,label='FedTwinCast')],2,.999)
 export(f,'R07-Coverage')
 f=canvas(2.25)
 by=read('margin_pooled').query("band=='all'").set_index(['model','method'])
 for j,sz in enumerate(X):
  a=panel(f,.138+j*.437,.225,.392,.585,zero=True)
  rows(a,tick[1:],j==0);highlight(a)
  for i,m in enumerate(sym[1:]):
   r=by.loc[(sz,m)];l,r=int(r.broken),int(r.fixed)
   a.barh(i,-l,.54,fc='white',ec=R,lw=.76,hatch='////')
   a.barh(i,r,.54,fc=ink(m),ec=ink(m),lw=.76)
   a.text(-l-6,i,f'{l}',ha='right',va='center',fontsize=8.4,color=R)
   a.text(r+6,i,f'{r}',ha='left',va='center',fontsize=8.4,color=ink(m))
  a.set_xlim(-208,208);a.set_xticks([-180,-90,0,90,180],['180','90','0','90','180'])
  a.set_xlabel('Prediction instances');axis_label(a,'('+chr(97+j)+') '+sizes[j])
 key(f,[Patch(facecolor='white',edgecolor=R,hatch='////',label='Correct to wrong'),Patch(facecolor=S,edgecolor=S,label='Wrong to correct')],2,1.)
 export(f,'R08-Margin')
def longitudinal():
 s=read('life_total_curve').query("arm=='original'").sort_values('version')
 f=canvas(2.34)
 for j in range(2):
  a=panel(f,.086+j*.498,.216,.381,.58,'y')
  if j==0:
   a.plot(s.version,s.full_ever_parameter_better_pct,marker='o',markevery=6,color=C,ms=3.5)
   a.plot(s.version,s.ever_up_pct,'--',marker='^',markevery=6,color=T,ms=4,mfc='white')
   a.plot(s.version,s.ever_down_pct,':',marker='s',markevery=6,color=R,ms=3.8,mfc='white')
   a.set_ylim(0,100);a.set_ylabel('Client paths (%)')
   axis_label(a,'(a) At least once')
  else:
   a.plot(s.version,s.up_pct,'--',marker='^',markevery=6,color=T,ms=4,mfc='white')
   a.plot(s.version,s.down_pct,':',marker='s',markevery=6,color=R,ms=3.8,mfc='white')
   a.set_ylim(0,1.19*max(s.up_pct.max(),s.down_pct.max()))
   a.set_ylabel('Client cases (%)')
   axis_label(a,'(b) At each test checkpoint')
  a.set_xlim(9,366);a.set_xticks([15,90,180,270,360]);a.set_xlabel('Round')
 key(f,[marker(C,'o','Parameter error fell'),marker(T,'^','Accuracy rose',False,'--'),marker(R,'s','Accuracy fell',False,':')],3,.999)
 export(f,'R09-Trajectories')
 f=canvas(2.23);d=read('life_total').set_index('arm')
 a=panel(f,.163,.216,.807,.595)
 rows(a,['Standard','Multi-view','FTC-R4','FTC-R4+'])
 a.set_xticks([0,20,40,60,80,100]);a.set_xlabel('Client paths (%)')
 a.set_xlim(0,100)
 c=[T,P,R,'#DDE5ED']
 labels=['Only gains','Both directions','Only drops','Neither']
 h=['','///','\\\\','']
 xs=['ever_only_up','ever_both','ever_only_down','always_unchanged']
 for i,arm in enumerate(arms):
  r=d.loc[arm];left=0
  for j,col in enumerate(xs):
   v=100*r[col]/r.n;back=c[j]
   a.barh(i,v,.6,left=left,fc=back if j in [0,3]else back+'25',ec=back if j!=3 else G,hatch=h[j],lw=.75)
   a.text(left+.5*v,i,f'{v:.1f}',ha='center',va='center',color='white'if j==0 else '#17283C',fontsize=9.1,
          bbox=dict(boxstyle='square,pad=.02',facecolor='white',edgecolor='none',alpha=.9)if j in [1,2]else None)
   left+=v
  assert abs(left-100)<1e-4
 axis_label(a,'Accuracy history across 60 paired checkpoints')
 key(f,[Patch(facecolor=b if j in [0,3] else b+'25',edgecolor=b if j!=3 else G,hatch=h[j],label=labels[j])for j,b in enumerate(c)],4,.999)
 export(f,'R10-Signs')
if __name__=='__main__':matched();longitudinal()
