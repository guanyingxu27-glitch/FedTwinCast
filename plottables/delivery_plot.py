"""Budget delivery. Combine both arms only if scheduled endpoints and decoded data coincide."""
from impact import *
FAMILIES=P0+['shaped']
DISPLAY=['FFA-LoRA','FlexLoRA','FedRot-LoRA','FedEx-LoRA','FedOTAB','Fed-SB','FTC-R4+']
def family(alias):
 if alias=='window':return 'fedsb'
 return alias.rstrip('0123456789')
def best(src,x,t,cohort,tag,m,k):
 rows=[a for a in query(src,model=x,task=t,cohort=cohort,band=tag)if family(a['method'])==m]
 assert len(rows)==(1 if m=='shaped' else 3)
 return (min if k=='ce' else max)(rows,key=lambda a:float(a[k]))
def raw(cohort,k):
 # Rows are paired within a model and task; the x domain is common in each column.
 f=figure(3.83)
 v0='strong_methods'if cohort=='initial'else'fresh_scores'
 v1='delivery_methods'
 form={'acc':'Test accuracy (%)','ce':'Test cross-entropy','f1':'Macro F1 (%)'}
 a0=Line2D([],[],marker='o',ms=4.4,mfc='white',mec=GREY,mew=1.02,ls='')
 a1=Line2D([],[],marker='o',ms=4.5,mfc=GREY,mec=GREY,ls='')
 a2=Line2D([],[],marker='D',ms=4.5,mfc=FTC,mec=FTC,ls='')
 legend(f,[(a0,'360 rounds'),(a1,'Best format at the byte limit'),(a2,'FTC-R4+ (both)')],3.66,3.686,9.45,.86,sep=2.5)
 for j,t in enumerate(jobs):
  start=.993+j*2.072
  head=task_labels[j];band=[];span=[]
  for i,x in enumerate(MODELS):
   up=1.983-1.607*i
   a=axis(f,start,start+1.84,up,up+1.355,grid='x')
   band.append(a);plain(a)
   if i==0:a.tick_params(axis='x',labelbottom=False,length=2.04)
   a.set_ylim(-.56,6.59)
   coord=[6,5,4,3,2,1,-.02]
   lab(a,coord,DISPLAY if not j else ['']*7)
   a.axhline(.49,lw=.54,c='#A8B4C4',zorder=1)
   L=prefix(3*i+j)
   a.set_title(L+head+', '+MLAB[i],fontsize=9.4,fontweight='bold',pad=2.95)
   for r,m in enumerate(FAMILIES):
    p=one(v0,model=x,task=t,method=m)
    q=best(v1,x,t,cohort,'wide',m,k)
    v,w=float(p[k]),float(q[k]);c=K[m][0];yy=coord[r]
    span.extend([v,w])
    if m=='shaped':
     assert np.isclose(v,w,rtol=0,atol=1.e-9) and int(q['min_round'])==int(q['max_round'])==360
     a.plot(w,yy,ls='',mfc=FTC,mec=FTC,color=FTC,marker='D',ms=4.75,mew=.62,zorder=4)
     point(L[1],m,v1,q,w,yy,'','',FTC,x+' '+t+' same round and cap',k,'transport')
    else:
     a.plot([v,w],[yy+.185,yy-.185],c=c,lw=.78,alpha=.88,zorder=2)
     a.plot(v,yy+.185,mfc='white',mec=c,mew=1.02,ms=4.07,marker='o',ls='',zorder=3)
     a.plot(w,yy-.185,mfc=c,mec=c,mew=.4,ms=4.,marker='o',ls='',zorder=4)
     point(L[1],m,v0,p,v,yy+.185,'','',c,x+' '+t+' round 360',k,'transport')
     point(L[1],m,v1,q,w,yy-.185,'','',c,x+' '+t+' cap '+q['method'],k,'transport')
  for a in band:
   trim(a,span,False)
   a.xaxis.set_major_locator(MaxNLocator(nbins=4,steps=[1,2,2.5,5,10]))
 textfig(f,3.991,.099,form[k],9.55)
 end(f,'budget_'+cohort+'_'+k)
def gain():
 def fetch(key,x,t):
  if key=='orig':
   src='paired_original_envelope'
   row=one(src,model=x,task=t,variant='fedtwincast',scope='named')
   return src,'fedtwincast',row,['acc_margin','maxgap_lo','maxgap_hi'],'pair',row['acc_ref']
  if key in ['shared','plus']:
   v='fedtwincast' if key=='shared' else 'shaped'
   src='strong_envelope';row=one(src,model=x,task=t,variant=v,comparison='six')
   return src,v,row,['margin','lower','upper'],'central',row['reference']
  src='delivery_envelope';row=one(src,model=x,task=t,band='wide',cohort='initial')
  return src,'shaped',row,['margin','lower','upper'],'central',row['ref']
 orchard('frontier_matched',['orig','shared','plus','cap'],['Original head','Shared head','FTC-R4+','FTC-R4+, cap'],fetch,
         'Accuracy relative to the strongest baseline (percentage points)',1.964)
def paired_gain():
 def table(key,x,t,rep):
  if rep and key=='plus':
   src='fresh_envelope';row=one(src,model=x,task=t,scope='six')
   return src,'shaped',row,['margin','lower','upper'],'central',row['ref']
  if key=='orig':
   src='paired_original_envelope'
   row=one(src,model=x,task=t,variant='fedtwincast',scope='named')
   return src,'fedtwincast',row,['acc_margin','maxgap_lo','maxgap_hi'],'pair',row['acc_ref']
  if key in ['shared','plus']:
   v='fedtwincast' if key=='shared' else 'shaped'
   src='strong_envelope';row=one(src,model=x,task=t,variant=v,comparison='six')
   return src,v,row,['margin','lower','upper'],'central',row['reference']
  src='delivery_envelope';row=one(src,model=x,task=t,band='wide',cohort='replicate'if rep else'initial')
  return src,'shaped',row,['margin','lower','upper'],'central',row['ref']
 name='frontier_paired'
 panels=['orig','shared','plus','cap']
 cols=['Standard head','Shared head','FTC-R4+','FTC-R4+, cap']
 axisname='Accuracy relative to the strongest baseline (percentage points)'
 area=1.964;units=True
 assert len(panels)==len(cols)
 f=figure(area)
 dx=5.82/len(panels)
 for j,(badge,txt) in enumerate(zip(panels,cols)):
  left=1.28+j*dx
  a=axis(f,left,left+dx-.185,.497,area-.264,grid='x')
  plain(a);lab(a,Y0,[label(v)for v in ORDER]if not j else ['']*6)
  a.set_title(prefix(j)+txt,fontsize=9.45,fontweight='bold',pad=2.1)
  a.set_ylim(-.55,6.55)
  for h in (1.75,4.25):a.axhline(h,c='#B8C5D1',lw=.5,zorder=1)
  a.axvline(0,c=BLACK,lw=.74,zorder=2)
  values=[0]
  for r,(x,t) in enumerate(ORDER):
   for rep in ([False,True] if j>=2 else [False]):
    source,kn,row,keys,kind,peer=table(badge,x,t,rep)
    h=Y0[r]+(0 if j<2 else (-.227 if rep else .227))
    mx,lo,hi=[float(row[k])for k in keys]
    point(prefix(j)[1],kn,source,row,mx,h,lo,hi,FTC,x+' '+t+' '+peer+(' repeat' if rep else ' initial'),keys[0],kind)
    values.extend([mx,lo,hi])
    a.hlines(h,lo,hi,lw=.87,color=FTC,zorder=3)
    a.vlines([lo,hi],h-.092,h+.092,lw=.68,color=FTC,zorder=3)
    a.plot(mx,h,mfc='white' if rep else FTC,mec=FTC,mew=.86,ls='',marker='s' if rep else 'o',ms=3.37 if rep else 3.88,zorder=4)
  left0,right0=min(values),max(values)
  extend=max(right0-left0,.012)*.124
  a.set_xlim(left0-extend,right0+extend)
  a.xaxis.set_major_locator(MaxNLocator(nbins=3 if len(panels)==4 else 4,steps=[1,2,2.5,5,10]))
  a.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:fp(x) if units else f'{x:.3f}'.rstrip('0').rstrip('.').replace('-','\N{MINUS SIGN}')))
 textfig(f,4.06,.105,axisname,9.35)
 end(f,name)
def limits(mode='central'):
 def fetch(key,x,t):
  code,cohort=key
  src='delivery_envelope';row=one(src,model=x,task=t,band=code,cohort=cohort)
  stem={'adjusted':'joint_','central':'','twelve':'both_'}[mode]
  return src,'shaped',row,['margin',stem+'lower',stem+'upper'],mode,row['ref']
 orchard('compare_cap_'+mode,[('wide','initial'),('wide','replicate'),('tight','initial'),('tight','replicate')],
    ['360, initial','360, repeat','240, initial','240, repeat'],fetch,'FTC-R4+ accuracy relative to the strongest baseline (percentage points)',2.096)
def protection(focus=None):
 if focus:
  regs=ORDER
  names=[label(tag)for tag in regs]
  levels=list(Y0)
  name='nonincrease_'+focus
 else:
  regs=['original','shared','low','shaped']
  names=['Standard head','Shared head','FTC-R4','FTC-R4+']
  levels=[5.65,3.9,2.1,.35]
  name='nonincrease_groups'
 styles=[('mean','Group mean','^','#B74545'),('full','All packets','s','#AC6A23'),
         ('singleton','Single packet','v','#288171'),('fedtwincast','Joint test','o',FTC)]
 sy=[]
 for k,l,m,c in styles:
  sy.append((Line2D([],[],ls='',marker=m,mfc=c if c==FTC else 'white',mec=c,ms=4.6),l))
 f=figure(2.809 if focus else 2.432)
 top=f.get_figheight()
 legend(f,sy,3.97,top-.118,fontsize=9.25,handle=1.02,sep=1.75)
 for j,(left,measure,nm,cap)in enumerate([(1.304,'harmed','Parameter error increases','Receiver-rounds'),(4.285,'ever_harm','Trajectories with an increase','Share of trajectories (%)')]):
  a=axis(f,left,left+2.713,.473,top-.452,grid='x')
  plain(a);a.set_ylim(-.68,6.68);lab(a,levels,names if not j else ['']*len(regs))
  for y in ([1.75,4.25]if focus else [1.227,3.,4.774]):a.axhline(y,c='#C7D1DA',lw=.5,zorder=1)
  a.set_title(prefix(j)+nm,fontsize=9.47,fontweight='bold',pad=2.05)
  for r,tag in enumerate(regs):
   src=focus+'_radio_metrics'if focus else tag+'_radio_methods'
   for h,(k,l,m,c) in enumerate(styles):
    arow=one(src,method=k,**(dict(model=tag[0],task=tag[1])if focus else {}))
    v=int(arow[measure])
    if j:x=v/int(arow['paths'])*100
    else:x=v
    y=levels[r]+(1.5-h)*(.24 if focus else .312)
    point(prefix(j)[1],k,src,arow,x,y,'','',c,names[r],measure,'safety')
    a.plot(x,y,color=c,marker=m,ls='',mew=.9,mfc=c if c==FTC else 'white',ms=3.54 if focus else 4.04,zorder=4)
  if j:
   a.set_xlim(-4,104);a.set_xticks([0,20,40,60,80,100])
  else:
   a.set_xscale('function',functions=(lambda v:np.log10(np.maximum(v+1.,.03)),lambda v:np.power(10.,v)-1.))
   tx=[0,10,100,1000,10000,100000,1000000]
   a.set_xlim(-.51,2.1e5 if focus else 2.1e6)
   marks=tx[:-1] if focus else tx
   a.set_xticks(marks)
   a.set_xticklabels(['0','10','100','1k','10k','100k','1M'][:len(marks)])
   cap='Receiver-rounds, log(1 + count)'
  textfig(f,left+1.356,.093,cap,9.26)
 end(f,name)
if __name__=='__main__':
 for cmd in sys.argv[1:]:
  if cmd in ['initial','replicate']:
   for k in ('acc','f1','ce'):raw(cmd,k)
  elif cmd=='safety':protection()
  elif cmd.startswith('risk:'):protection(cmd.split(':')[1])
  elif cmd=='gain':gain()
  elif cmd=='paired':paired_gain()
  elif cmd=='limits':
   for mode in ('central','adjusted','twelve'):limits(mode)
  else:raise ValueError(cmd)