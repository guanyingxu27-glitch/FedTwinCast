"""Compression stress tests. Every marker retains its source table and original line."""
from dossier import *
K.update({'single':(FTC,'^',(0,(2,2)),'FTC-R2','#A3BDE1','..'),
          'tuned':(FTC,'D',(0,(3,1,1,1)),'FTC-R2 + opt.','#AEC7E5','///'),
          'shaped':(FTC,'s',(0,(3,2)),'FTC-R4 + opt.','#ABC4DF','//'),
          'identity':(FTC,'v',(0,(4,2)),'FTC-R4, fixed lr','#AAB7CE','xx'),
          'dual':(FTC,'P',(0,(2,1,1,1)),'FTC, two modes','#DAE6F4','//'),
          'sb16':('#865A28','v',(0,(3,1)),'Fed-SB (16)','#F7D4A3','..')})
P0=['ffa','flex','rot','fedex','fedotab','fedsb']
ORDER=[(x,t)for t in jobs for x in MODELS]
Y0=np.array([6,5,3.5,2.5,1,0])
def lab(ax,y,txt):
 ax.set_yticks(y,txt)
 ax.tick_params(axis='y',length=0,pad=3.4)
 for k in ax.get_yticklabels():
  if k.get_text().startswith(('FTC','FedTwin')):k.set_color(FTC);k.set_fontweight('bold')
def trim(ax,vals,zero=True):
 a=min(vals);b=max(vals)
 if zero:a=min(0.,a);b=max(0.,b)
 w=max(b-a,1.e-3)
 ax.set_xlim(a-.099*w,b+.1*w)
 ax.xaxis.set_major_locator(MaxNLocator(nbins=4,steps=[1,2,2.5,5,10]))
 ax.xaxis.set_major_formatter(FuncFormatter(lambda v,pos:fp(v)if abs(v)>=.1 else f'{v:.3f}'.rstrip('0').rstrip('.').replace('-','\N{MINUS SIGN}')))
def intervals(level='primary',scope='augmented'):
 sel={'primary':['fedtwincast','low','single'],'opt':['shaped','tuned'],'binary':['low','single','dual']}[level]
 name='extended_'+level
 src='strong_envelope'
 f=figure(2.13)
 xs=[1.29,3.252,5.214] if len(sel)==3 else [1.298,4.317]
 wd=1.745 if len(sel)==3 else 2.707
 allv=[]
 for j,m in enumerate(sel):
  a=axis(f,xs[j],xs[j]+wd,.50,1.871,grid='x')
  a.set_title(prefix(j)+K[m][3],fontsize=9.65,fontweight='bold',pad=2.4)
  a.axvline(0,c=BLACK,lw=.67,zorder=1.9)
  for loc in (1.75,4.25):a.axhline(loc,c='#B7C3CF',lw=.53,zorder=1)
  plain(a);lab(a,Y0,[label(k)for k in ORDER]if j==0 else ['']*6)
  a.set_ylim(-.55,6.55)
  for s0,(x,t) in enumerate(ORDER):
   r=one(src,model=x,task=t,comparison=scope,variant=m)
   y=Y0[s0]
   mid,lo,hi,sl,sh=[float(r[k])for k in ('margin','lower','upper','joint_lower','joint_upper')]
   a.hlines(y,sl,sh,lw=.61,color=FTC,zorder=3)
   a.vlines([sl,sh],y-.107,y+.107,lw=.51,color=FTC,zorder=3)
   a.hlines(y,lo,hi,lw=1.91,color=FTC,zorder=3)
   a.plot(mid,y,marker=mk[s0%2],ls='',mfc='white'if s0%2==0 else FTC,mec=FTC,mew=1.0,ms=4.5 if s0%2==0 else 3.82,zorder=4)
   point(prefix(j)[1],m,src,r,mid,y,lo,hi,FTC,'95%, reselecting best peer','margin','central')
   point(prefix(j)[1],m,src,r,mid,y,sl,sh,FTC,'Bonferroni across six cells','margin','adjusted')
   allv.extend((sl,sh,mid))
 for a in f.axes:trim(a,allv)
 textfig(f,4.03,.103,'Accuracy relative to the strongest baseline (percentage points)',9.2)
 end(f,name)
def capplot(met='acc'):
 source='augmented_cap_methods'
 f=figure(3.93)
 line=(P0+['sb16','low'])[::-1]
 nm={'acc':'Test accuracy (%)','macro_f1':'Test macro-F1 (%)','ce':'Test cross-entropy'}[met]
 for i,t in enumerate(jobs):
  for jj,x in enumerate(MODELS):
   pan=i+3*jj
   left=1.101+i*2.047
   by=.43+(1-jj)*1.791
   a=axis(f,left,left+1.868,by,by+1.391,grid='x')
   limitlabel(a,pan,t,x)
   lab(a,np.arange(len(line)),[K[m][3]for m in line] if not i else ['']*len(line))
   vals=[]
   a.set_ylim(-.57,len(line)-.40)
   for pos,m in enumerate(line):
    q=one(source,model=x,task=t,method=m)
    num=float(q[met])
    k='crossed' if met=='acc' else met
    lo,hi=[float(q[k+z])for z in ['_lo','_hi']]
    co=K[m][0]
    vals.extend([num,lo,hi])
    a.hlines(pos,lo,hi,lw=.96,color=co,zorder=3)
    a.vlines([lo,hi],pos-.137,pos+.137,lw=.71,color=co,zorder=3)
    a.plot(num,pos,marker=K[m][1],mfc=co if m=='low' else 'white',mec=co,ms=4.05,mew=.86,zorder=4)
    point(prefix(pan)[1],m,source,q,num,pos,lo,hi,co,'Restricted by the same total bytes',met,'absolute')
   a.axhline(.5,c='#A7B7C7',lw=.73,zorder=2)
   trim(a,vals,False)
 textfig(f,4.09,.084,nm,9.5)
 end(f,'cap_main_'+met)
def formats_panel():
 src='transport_methods';f=figure(3.93)
 tags=['fp','fp16','q4','low']
 co=['#536479','#946522','#794D88',FTC]
 labels=['32-bit','16-bit','4-bit','FTC-R4']
 mars=['s','^','D','o']
 pts=[(Line2D([],[],ls='',marker=mars[j],ms=4.4 if j==3 else 3.88,mfc=c if j in (1,3)else 'white',mec=c,lw=1.),labels[j])for j,c in enumerate(co)]
 legend(f,pts,3.89,3.788,fontsize=9.25,handle=1.05,cols=4,sep=1.99)
 for i,t in enumerate(jobs):
  for jj,x in enumerate(MODELS):
   pan=i+3*jj;left=1.048+i*2.066;by=.451+(1-jj)*1.626
   a=axis(f,left,left+1.875,by,by+1.263,grid='x')
   limitlabel(a,pan,t,x)
   active=['low']+P0[::-1]
   lab(a,np.arange(len(active)),[K[m][3] for m in active]if not i else ['']*7)
   a.set_ylim(-.52,6.54)
   a.axhline(.5,c='#A7B5C2',lw=.68,zorder=1)
   vals=[]
   for pos,m in enumerate(active):
    keys=[m,m+'16' if m!='fedsb' else 'sb16',m+'4'] if m!='low'else ['low']
    nums=[]
    for j,tag in enumerate(keys):
     j=j if pos else 3
     row=one(src,method=tag,model=x,task=t)
     num=float(row['acc']);nums.append(num);vals.append(num)
     y=pos+([.182,0,-.182,0][j])
     point(prefix(pan)[1],tag,src,row,num,y,'','',co[j],labels[j],'acc','precision')
     a.plot(num,y,marker=mars[j],ms=4.3 if not pos else 3.55,ls='',mfc=co[j] if j in (1,3) else 'white',mew=.84,mec=co[j],zorder=4)
    if pos:a.hlines(pos,min(nums),max(nums),color='#BEC8D2',lw=.75,zorder=1.9)
   trim(a,vals,False)
 textfig(f,4.08,.087,'Accuracy at the last affordable round (%)',9.37)
 end(f,'transports')
def compare_caps():
 sets=['paired_cap_envelope','augmented_cap_envelope','transport_envelope']
 names=['32-bit','With 16-bit Fed-SB','All three precisions']
 f=figure(2.09);allv=[]
 for j,(src,title)in enumerate(zip(sets,names)):
  left=1.278+1.971*j
  a=axis(f,left,left+1.748,.47,1.818,grid='x')
  a.set_title(prefix(j)+title,fontsize=9.31,fontweight='bold',pad=2.6)
  a.set_ylim(-.56,6.56)
  plain(a);lab(a,Y0,[label(c)for c in ORDER]if not j else ['']*6)
  a.axvline(0,c=BLACK,lw=.79,zorder=2)
  for mid in [1.75,4.25]:a.axhline(mid,color='#C1CDD7',lw=.5)
  for h,(x,t) in enumerate(ORDER):
   if j<2:
    q=one(src,model=x,task=t,variant='low',scope='named')
    z=['acc_margin','maxgap_lo','maxgap_hi']
   else:
    q=one(src,model=x,task=t)
    z=['margin','lower','upper']
   m,lo,hi=[float(q[k])for k in z];allv.extend([m,lo,hi])
   a.hlines(Y0[h],lo,hi,color=FTC,lw=1.09,zorder=3)
   a.vlines([lo,hi],Y0[h]-.109,Y0[h]+.109,color=FTC,lw=.68,zorder=3)
   a.plot(m,Y0[h],marker=mk[h%2],ms=4.4 if not h%2 else 3.78,mfc=FTC if h%2 else 'white',mec=FTC,mew=.94,ls='',zorder=4)
   point(prefix(j)[1],'low',src,q,m,Y0[h],lo,hi,FTC,'Peak among included protocol options',z[0],'pair'if j<2 else 'central')
 for a in f.axes:trim(a,allv)
 textfig(f,4.05,.095,'Accuracy relative to the strongest baseline (percentage points)',9.3)
 end(f,'capacity_pressure')
if __name__=='__main__':
 for step in sys.argv[1:]:
  if step=='cap':
   for met in ('acc','macro_f1','ce'):capplot(met)
  if step=='stress':formats_panel();compare_caps()
  if step in ('primary','opt','binary'):intervals(step)
