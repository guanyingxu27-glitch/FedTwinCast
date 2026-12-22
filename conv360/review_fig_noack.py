"""Fixed gain policy versus no-feedback original on identical reliable streams."""
from review_figures import *
from matplotlib.ticker import MaxNLocator
def benefit():
 u=read('noack_cells');assert len(u)==36
 ms=[FTC,'low','shaped'];f=canvas(2.56)
 lower=min(0,u.diff_acc_lo.min());upper=max(0,u.diff_acc_hi.max());pad=max(.001,.075*(upper-lower))
 for j,m in enumerate(ms):
  a=panel(f,.158+.286*j,.177,.255,.593,zero=True)
  rows(a,labels,not j);axis_label(a,name_of(m))
  for k,r in enumerate(['rounds','cap']):
   t=aligned(u[(u.method==m)&(u.rule==r)])
   band(a,t.diff_acc,np.arange(6)+.35*(k-.5),t.diff_acc_lo,t.diff_acc_hi,C,['s','o'][k],bool(k))
  a.set_xlim(lower-pad,upper+pad);a.set_xticks([-.1,0,.1,.2]);assert lower-pad<-.1 and upper+pad>.2
  a.axhline(1.5,lw=.65,color=L);a.axhline(3.5,lw=.65,color=L)
 key(f,[marker(C,'s','Equal rounds',False,'none'),marker(C,'o','Equal byte limit',True,'none')],2,.998)
 f.text(.564,.015,'Accuracy relative to the no-feedback original (pp)',ha='center',fontsize=9.3)
 export(f,'R35-NoFeedback')
def changes():
 x=read('noack_checkpoints');assert len(x)==108*66
 f=canvas(2.20)
 for j,m in enumerate([FTC,'low','shaped']):
  a=panel(f,.089+j*.31,.222,.276,.583,'y',True)
  raw=x[x.method==m];assert len(raw)==36*66
  q=raw.groupby('t')[['loss','fix','argmax','n']].sum()
  assert q.index[-1]==360 and (q.loc[q.index<14,'argmax']==0).all()
  # Trials share target sequences and participants; keep both directions.
  for y,c,k,mark in [('fix',C,1,'o'),('loss',R,-1,'s')]:
   a.plot(q.index,k*q[y].cumsum(),marker=mark,ms=3.25,mfc=c if k==1 else 'white',mec=c,mew=.7,
       markevery=(1 if k==1 else 4,6),color=c,ls='-'if k==1 else '--',lw=1.1)
  axis_label(a,name_of(m))
  a.set_xlabel('Round');a.set_xlim(-4,364);a.set_xticks([0,90,180,270,360]);a.tick_params(axis='y',labelsize=8.2)
  if j==0:a.set_ylabel('Cumulative flips')
 extent=max(max(abs(v)for v in a.get_ylim())for a in f.axes)
 for j,a in enumerate(f.axes):
  a.set_ylim(-extent,extent);a.set_yticks([-600,-300,0,300,600]);assert extent>=600
  if j:a.tick_params(axis='y',labelleft=False)
 key(f,[marker(C,'o','Wrong to correct (+)'),marker(R,'s','Correct to wrong (−)',False,'--')],2,.999)
 export(f,'R36-Flips')
if __name__=='__main__':benefit();changes()
