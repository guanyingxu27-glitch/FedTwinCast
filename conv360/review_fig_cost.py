"""Byte-to-quality trajectories and thresholds. Labels denote measured checkpoints only."""
from review_figures import *
styles=[('#167C77','^',(0,(4.2,1.0))),('#7556A4','v',(0,(1.45,1.2))),('#9F671E','p',(0,(6,2.0))),
        ('#AB4C68','D',(0,(4.6,1.5,1.05,1.5))),('#427592','P',(0,(2.75,1,1,1))),('#925542','h',(0,(4.9,1.35))),
        ('#414C60','s',(0,(4,1.45))),(C,'o',(0,(4,1.5))),(C,'>',(0,(2.1,1.3))),(C,'o','-')]
def recipe(j):
 col,m,ls=styles[j]
 return dict(color=col,marker=m,linestyle=ls,lw=1.12 if j>=7 else .81,ms=3.4,mew=.73,mfc=col if j==9 else 'white',mec=col,zorder=2.+j*.16)
def linekey(f):
 h=[]
 for j in [0,5,1,6,2,7,3,8,4,9]:
  style=recipe(j);style['ms']=4.15
  h.append(Line2D([],[],**style,label=display[j]))
 f.legend(handles=h,loc='upper center',ncol=5,bbox_to_anchor=(.5,.997),columnspacing=1.17,frameon=False,handlelength=2.05,handletextpad=.46,borderaxespad=0.,labelspacing=.25)
def series(metric='accuracy',unit='total_B',out='R27-AccuracyBytes'):
 time=unit!='total_B'
 tab=read('elapsed_curves'if time else 'locked_curves')
 assert len(tab)==23760 and tab[unit].notna().all()
 limits={'massive':[(46,86,[50,60,70,80]),(38,86,[40,50,60,70,80])],'clinc':[(93.5,96.34,[94,95,96]),(92.6,95.65,[93,94,95])],
         'banking':[(88.45,92.54,[89,90,91,92]),(83.6,89.95,[84,86,88])]}
 if metric=='f1':limits['massive']=[(41,82,[45,55,65,75]),(36,82,[40,50,60,70,80])]
 if time:
  start=0;stop=tab[unit].max();pos=[0,1,5,20,100,300,600];pos=[p for p in pos if p<stop*1.1]
 else:start=1.6;stop=3300;pos=[2,10,100,1000]
 f=canvas(3.46)
 for ix,q in enumerate(X):
  for it,t in enumerate(TKS):
   a=panel(f,.078+.311*it,.505-.367*ix,.278,.313,grid='y')
   sub=tab[(tab.model==q)&(tab.task==t)]
   if not ix:axis_label(a,TN[it],1.02)
   if not it:a.set_ylabel(sizes[ix]+'  '+('accuracy'if metric=='accuracy'else'macro-F1')+' (%)',fontsize=9.15)
   lo,hi,y=limits[t][ix]
   for j,m in enumerate(compare):
    r=sub[sub.method==m].groupby('round')
    assert (r.size()==6).all() and len(r)==66
    x=r[unit].mean().values/(1 if time else 1e6);v=r[metric].mean().values
    assert np.all(np.diff(x)>0) and v.min()>lo and v.max()<hi and x.min()>=start and x.max()<stop,(q,t,m,x.min(),x.max(),v.min(),v.max())
    # mark at staggered log intervals. Avoid thick patches of symbols at initialization.
    xm=np.log(x+int(time));where=np.linspace(xm[0],xm[-1],18)[j%3::3]
    js=np.unique(np.abs(xm[:,None]-where).argmin(0)).tolist()
    a.plot(x,v,markevery=js,**recipe(j))
   if time:
    a.set_xscale('function',functions=(np.log1p,np.expm1));a.set_xlim(-.09,stop*1.09)
   else:a.set_xscale('log');a.set_xlim(start,stop)
   a.set_xticks(pos,list(map(str,pos))if ix else ['']*len(pos))
   a.minorticks_off()
   a.set_yticks(y);a.set_ylim(lo,hi)
 linekey(f)
 f.text(.524,.01,('Elapsed time incl. evaluation (s)'if unit=='elapsed_s'else 'Training and delivery time (s)' if unit=='fit_s'else 'Cumulative communication (MB)'),ha='center',fontsize=9.6)
 export(f,out)
def hit():
 # show all unachieved cells, including partial successes. Do not impute an endpoint.
 t=read('locked_targets').query('target=="absolute"')
 f=canvas(2.91)
 for j,task in enumerate(TKS):
  a=panel(f,.154+.286*j,.156,.252,.628);rows(a,display,j==0);highlight(a);a.set_xscale('log')
  a.set_xticks([3,10,100,1000],['3','10','100','1,000']);a.minorticks_off()
  a.set_xlim(1.72,27500);a.axvspan(2110,27500,fc='#F1F4F8');a.axvline(2110,lw=.64,color='#ADB9C7')
  a.axhline(6.5,color=L,lw=.67)
  for i,q in enumerate(X):
   dd=t[(t.model==q)&(t.task==task)].set_index('method')
   for v,m in enumerate(compare):
    r=dd.loc[m];y=v+(i-.5)*.405;c=C if v>=7 else S
    if r.reached==6:
     assert 1.8e6<r.min_B<=r.max_B<2100e6
     a.hlines(y,r.min_B/1e6,r.max_B/1e6,color=c,linewidth=.9)
     a.plot(r.all_reached_B/1e6,y,color=c,ms=4.1,mew=.85,marker=['o','s'][i],mfc=c if i==0 else 'white',zorder=4)
    else:
     a.text(4260 if not i else 14200,v,('○' if not i else '□')+str(int(r.reached)),fontsize=8.1,va='center',ha='center',color=c,weight='bold' if m.startswith(('low','shaped','fedtwincast'))else'normal')
  axis_label(a,TN[j]+'  '+str([80,95,90][j])+'%')
 key(f,[marker(S,'o','1.5B'), marker(S,'s','3B',False),Patch(fc='#F1F4F8',ec=L,label='Fewer than six hits (count)')],3,.99)
 f.text(.568,.015,'Communication at first observed hit (MB)',ha='center',fontsize=9.5)
 export(f,'R29-Targets')
def ledger():
 d=read('locked_curves');p=d[d['round']==360].groupby('method')[['init_B','up_B','down_B','feedback_B','total_B']].mean().loc[compare]/1e6
 assert np.allclose(p.iloc[:,:4].sum(axis=1),p.total_B)
 f=canvas(2.92)
 ii=np.arange(len(compare));cc=[u[0]for u in styles]
 keys=['up_B','down_B','total_B']
 for j,(k,name) in enumerate(zip(keys,['Uplink','Downlink','Total incl. setup and ACKs'])):
  a=panel(f,.155+.283*j,.15,.25,.725)
  rows(a,display,j==0);highlight(a)
  a.set_xscale('log');a.set_xlim(.83,99500);a.set_xticks([1,10,100,1000],['1','10','100','1,000'])
  a.minorticks_off()
  a.axhline(6.5,color=L,lw=.64)
  for i,m in enumerate(compare):
   x=p.loc[m,k];c=cc[i];assert x>1
   a.hlines(i,1,x,color=c,lw=.97);a.plot(x,i,marker=styles[i][1],ms=4.15,mew=.86,mec=c,mfc=c if i==9 else'white',zorder=3)
   a.text(x*1.52,i,f'{x:,.2f}' if x<100 else f'{x:,.1f}',ha='left',va='center',color=c,fontsize=8.25,fontweight='bold' if i>=7 else 'normal')
  axis_label(a,name)
 f.text(.557,.015,'Communication over 360 rounds (MB)',ha='center',fontsize=9.5)
 export(f,'R30-Total')
if __name__=='__main__':
 series();series('f1','total_B','R28-F1Bytes');hit();ledger()
