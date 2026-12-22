"""Empirical benefit and cost. All counts are on matched cases; neither axis is a channel probability."""
from review_figures import *
def ledger():
 t=read('service_requests').query("cap==128 and n==24")
 a0=read('service_all').query("cap==128 and n==24 and family=='gnb'")
 v=a0.groupby('tau')[['no_pre','ack_payload','paid']].max()
 assert len(a0)==345 and len(v)==23 and (a0['no_pre']-a0.ack_payload==a0.paid).all()
 f=canvas(2.42)
 a=panel(f,.082,.224,.38,.566,'y',True)
 for j,(scenario,col,mk,ls)in enumerate([('cell30',C,'o','-'),('gnb',T,'s','--'),('iid30',O,'^',':')]):
  z=t[t.family==scenario].sort_values('tau')
  a.plot(z.tau,z.reference_feedback_B-z.feedback_B,marker=mk,color=col,ls=ls,ms=4,markevery=3,mfc=col if not j else 'white')
 a.set_ylim(-110,482);a.set_yticks([-100,0,100,200,300,400])
 a.set_xticks([1,4,8,12,16,20,23]);a.set_xlim(.45,23.55);a.set_xlabel('Request version')
 a.set_ylabel('Bytes saved over 24 versions');axis_label(a,'(a) Relative to periodic bitmaps')
 a=panel(f,.579,.224,.386,.566,'y')
 a.axhline(128,c=S,lw=.92,ls=(0,(1,2)))
 for j,(col,mk,ls,nm)in enumerate([(R,'v','--','no_pre'),(C,'o','-','ack_payload')]):
  a.plot(v.index,v[nm],marker=mk,color=col,ls=ls,ms=3.7,markevery=(1-j,2),mfc=col if j else 'white')
 a.set_ylim(10,196);a.set_yticks([32,64,96,128,160,192])
 a.set_xticks([1,4,8,12,16,20,23]);a.set_xlim(.45,23.55);a.set_xlabel('Request version')
 a.set_ylabel('Peak ACK payload (B)');axis_label(a,'(b) Worst of 15 base-station traces')
 for x,items in [(.262,[marker(C,'o','Cell, 30 ms'),marker(T,'s','5G',False,'--'),marker(O,'^','IID, 30%',False,':')]),(.759,[marker(R,'v','No prepayment',False,'--'),marker(C,'o','FedTwinCast')])]:
  f.legend(handles=items,loc='upper center',ncol=len(items),bbox_to_anchor=(x,.998),columnspacing=1.08,frameon=False,handlelength=1.5,handletextpad=.44,borderaxespad=.1,fontsize=8.85)
 export(f,'R17-Billing')
def target():
 z=read('fidelity').query("panel=='balanced'")
 order=['mean','full','singleton','local_projection','fedtwincast']
 f=canvas(2.39)
 for j,sz in enumerate(X):
  x=z[z.model==sz].set_index('method').loc[order]
  a=panel(f,.156 if j==0 else .59,.20,.359 if j==0 else .361,.622,'x',True)
  rows(a,['Mean','Full','Single','Local proj.','FedTwinCast'],not j)
  for r,(_,m)in enumerate(x.iterrows()):
   c=m.moved_to-m.moved_from;g=m['fix']-m['broken']
   a.plot([c,g],[r,r],c='#A4B1C0',linewidth=.94)
   color=C if r==4 else S
   a.plot(c,r,marker='D',ls='none',mec=color,mfc='white',ms=5,mew=1.08)
   a.plot(g,r,marker='o',ls='none',mec=color,mfc=color,ms=4.3)
  if not j:
   a.get_yticklabels()[-1].set_color(C);a.get_yticklabels()[-1].set_weight('bold')
  a.set_xticks([-40,-20,0,20,40,60]);a.set_xlim(-52,63)
  a.set_xlabel('Net change in matched predictions');axis_label(a,'('+chr(97+j)+') '+sizes[j])
 key(f,[marker(S,'D','Matches with the full model',False,'none'),marker(S,'o','Matches with the true label',True,'none')],2,.998)
 export(f,'R18-Fidelity')
if __name__=='__main__':
 ledger();target()
