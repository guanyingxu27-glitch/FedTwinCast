"""Matched payload counts and paired endpoint contrasts for the original and repeated cohorts."""
from review_fig_cost import *
def affordable():
 d=read('cap_ledger')
 names=base+['right',FTC,'low','shaped'];pairs=np.arange(len(names))
 f=canvas(2.72)
 for i,wire in enumerate(['32','16','4']):
  a=panel(f,.161+.284*i,.158,.248,.711)
  rows(a,display,not i);highlight(a);axis_label(a,['FP32','FP16','Blockwise 4-bit'][i])
  a.set_xscale('log');a.set_xlim(.72,54100)
  a.set_xticks([1,10,100,1000],['1','10','100','1,000']);a.minorticks_off()
  a.axhline(5.5,lw=.6,color=L)
  for j,m in enumerate(names):
   x=d[d.method==(m+wire if j<6 else m)]
   assert len(x)>0
   lo=int(x.min_round.min());hi=int(x.max_round.max())
   label=f'{lo:,}' if lo==hi else f'{lo:,}–{hi:,}'
   c=styles[j][0];y=pairs[j]
   a.hlines(y,1.,hi,color=G if j<7 else C,lw=.86)
   a.hlines(y,lo,hi,color=c,lw=2.75)
   a.plot(hi,y,marker=styles[j][1],ms=4,mew=.85,mfc=c if j==9 else'white',mec=c,zorder=5)
   a.text(hi*1.4 if hi<=1000 else lo/1.55,y,label,fontsize=8.5,va='center',ha='left'if hi<=1000 else'right',color=c,
        bbox=dict(boxstyle='square,pad=.05',fc='white',ec='none'),weight='bold'if j==9 else 'normal')
 f.text(.565,.016,'Affordable full rounds under the FTC-R4+ byte cap',ha='center',fontsize=9.6)
 export(f,'R33-Rounds')
def samebudget():
 d=read('cap_envelope')
 f=canvas(2.55)
 for j,(m,label,hi,tick)in enumerate([('acc','Accuracy (pp)',8.8,[0,2,4,6,8]),('f1','Macro-F1 (pp)',13,[0,3,6,9,12]),('ce','Cross-entropy reduction',.36,[0,.1,.2,.3])]):
  a=panel(f,.155+.284*j,.185,.256,.589,zero=True);rows(a,labels,j==0);a.set_xlim(-.045*hi,hi);a.set_xticks(tick);axis_label(a,label)
  for i,g in enumerate(['initial','replicate']):
   s=aligned(d[(d.metric==m)&(d.method=='shaped')&(d.cohort==g)])
   assert s.hi.max()<=hi and s.lo.min()>-.04*hi
   band(a,s.change,np.arange(6)+(i-.5)*.376,s.lo,s.hi,C,'os'[i],not i)
 key(f,[marker(C,'o','Original seeds'),marker(C,'s','Replication seeds',False)],2,.997)
 f.text(.565,.02,'FTC-R4+ advantage over the best of 18 configurations',ha='center',fontsize=9.5)
 export(f,'R34-FixedBudget')
if __name__=='__main__':affordable();samebudget()
