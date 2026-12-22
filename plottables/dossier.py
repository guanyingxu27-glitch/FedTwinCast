"""Vector figures derived from audited comparison tables.
All axes use physical inches, TNR 8.5--10 pt. Each series has CSV provenance.
"""
from viz import *
import viz as base
from matplotlib.ticker import MaxNLocator,FuncFormatter
from matplotlib.colors import to_rgba
import itertools
base.OUT.mkdir(parents=True,exist_ok=True)
base.CACHE.clear();base.IND.clear()
K.update({'low':(FTC,'>',(0,(3.4,1.3)),'FTC-R4','#A3BDDF','///'),
          'uplink':(FTC,'s',(0,(3.4,1.3)),'Compressed uplink','#D1E1F1','///'),
          'reference':('#51617B','D',(0,(4,1.2)),'Full B','#CCD6E5','...'),
          'original':('#8E6146','v',(0,(2,1.3)),'Original readout','#EBCBB7','xx'),
          'down':(FTC,'o','-','Ten-packet downlink',FTC,''),
          'band_joint':(FTC,'s',(0,(3.1,1.6)),'FTC + bands','#ABC5E3','///'),
          'band_copy':('#694B97','^',(0,(4,1.4)),'Bands only','#CFC2DC','..'),
          'active_bands':('#955638','D',(0,(4,1,1,1)),'Active groups','#E1BBAA','xx')})
MN=METH+['low']
K.update({'shaped':(FTC,'o','-','FTC-R4+','#A3BDDF','//')})
ALT=[m for m in METH if m!='fedtwincast']+['low','shaped']
mk=['o','s']
color=['#86643E',FTC]
def label(cell):
 x,t=cell
 return task_labels[jobs.index(t)]+', '+MLAB[MODELS.index(x)]
def prefix(i):
 return '('+chr(97+i)+') '
def fp(x):
 return f'{x:.2f}'.rstrip('0').rstrip('.').replace('-','\N{MINUS SIGN}')
def plain(ax):
 ax.tick_params(axis='both',labelsize=8.25)
 ax.set_axisbelow(True)
def end(f,n):
 # Detect a wide tick label encroaching on the adjacent panel, even when
 # there is no neighbouring text at that precise height.
 f.canvas.draw();rn=f.canvas.get_renderer()
 warnings=[]
 for index,a in enumerate(f.axes):
  for d in [a.xaxis,a.yaxis]:
   labels=[d.label]+list(d.get_ticklabels())
   for t in labels:
    if not t.get_visible() or not t.get_text():continue
    b=t.get_window_extent(rn)
    for j,peer in enumerate(f.axes):
     if j==index:continue
     c=peer.get_window_extent(rn)
     if min(c.y1,b.y1)-max(c.y0,b.y0)>0 and min(c.x1,b.x1)-max(c.x0,b.x0)>-1.5:
      warnings.append((index,j,t.get_text()))
 if warnings:print('GUTTER',n,warnings[:5])
 if not os.getenv('DRAFT'):assert not warnings
 finish(f,n)
def explainer():
 source='attribution_contrasts'
 kinds=['reference','down','uplink']
 names=['Shared readout','Downlink only','Uplink only']
 order=[(x,t) for t in jobs for x in MODELS]
 y=np.array([5.4,4.6,3,2.2,.6,-.2])
 f=figure(1.93)
 xs=[1.31,3.33,5.35]
 for p,(kind,nx)in enumerate(zip(kinds,xs)):
  ax=axis(f,nx,nx+1.68,.42,1.86,grid='x')
  plain(ax);ax.tick_params(axis='y',length=0,pad=3)
  ax.set_yticks(y,[label(a) for a in order] if not p else ['']*6)
  for h in [3.8,1.4]:ax.axhline(h,color='#CED4DB',lw=.42,zorder=0)
  ax.set_ylim(-.68,5.87)
  vals=[0.]
  for j,(x,t) in enumerate(order):
   r=one(source,model=x,task=t,arm=kind)
   c=K[kind][0];a,b,d=[float(r['acc'+k]) for k in ['','_lo','_hi']];vals+=[b,d,a]
   point(prefix(p)[1],kind,source,r,a,y[j],b,d,c,'95% paired seed bootstrap','acc','')
   hollow=x=='q30'
   ax.hlines(y[j],b,d,color=c,lw=1.17,zorder=3)
   ax.vlines([b,d],y[j]-.091,y[j]+.091,color=c,lw=.72,zorder=3)
   ax.plot(a,y[j],marker=mk[MODELS.index(x)],mfc='white' if hollow else c,mec=c,mew=1.,ms=4.1,zorder=4)
  a,b=min(vals),max(vals);w=max(.04,b-a)
  ax.set_xlim(a-.10*w,b+.118*w);ax.axvline(0,c=BLACK,lw=.69,zorder=1.4)
  ax.xaxis.set_major_locator(MaxNLocator(nbins=4,steps=[1,2,5,10],prune=None))
  ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:fp(x)))
  cap(f,p,nx+.84,names,.083,9.3)
 end(f,'attribution')
def learner(var='test_acc',name='learning',limited=False,paper=False,extra=False):
 # Synchronous checkpoints. A logarithmic display of 1 + round separates early trials.
 short=paper and var=='train_ce'
 fig=figure((2.68 if short else 3.116) if paper else 3.53)
 methods=MN if not limited else ['right','fedex','rot','flex','fedsb','fedtwincast','low']
 if extra:methods=ALT
 pp=var.endswith('acc') or var.endswith('f1')
 logvar=var.endswith('ce')
 def sty(m,j):
  kw=marker(m,j%11,11)
  kw.update(lw=1.22 if m in ('fedtwincast','shaped') else (1.08 if m=='low' else .73),ms=3.1,markeredgewidth=.65)
  if m=='shaped':kw.update(markerfacecolor=FTC,zorder=5.7)
  if m=='low':kw.update(markerfacecolor='white',zorder=5.2)
  return kw
 def kind(m):return 'evo_curves' if extra else 'frame_steps' if m=='low' else 'shared_curves'
 items=[]
 for j,m in enumerate(methods):
  kw=sty(m,0);kw.pop('markevery');kw.pop('zorder')
  items.append((Line2D([],[],**kw),K[m][3]))
 if not short:legend(fig,items,3.73,2.92 if paper else 3.344,fontsize=8.5,handle=1.72,cols=5 if not limited else 4,sep=1.28)
 for ti,t in enumerate(jobs):
  for xi,x in enumerate(MODELS):
   lx=.62+ti*2.238;by=(1.565-1.151*xi)if paper else 1.77-1.327*xi;tx=ti+xi*3
   ax=axis(fig,lx,lx+1.824,by,by+(.884 if paper else 1.099))
   plain(ax)
   if not xi:ax.set_title(prefix(ti)+task_labels[ti],pad=2,fontsize=9.1,fontweight='bold')
   lines=[]
   for j,m in enumerate(methods):
    src=kind(m)
    col=var
    rows=query(src,model=x,task=t,method=m)
    assert len(rows)==66
    r,v,e=data(ax,prefix(tx)[1],m,src,rows,'round',col)
    assert np.all(np.diff(r)>0) and r[0]==0 and r[-1]==360
    assert np.all(v>0)
    lines.extend(v)
    style=sty(m,j)
    # Sparse staggered markers at recorded checks, distributed over the plotted x-axis.
    g=np.log1p(r)/np.log(361.)
    ticks=np.array([.178,.384,.592,.794,.948])+((j*7)%10-4.5)*.014
    style['markevery']=sorted(set(int(abs(g-x0).argmin()) for x0 in ticks if x0<1))
    if 'mfc' in style:style['markerfacecolor']=style.pop('mfc')
    ax.plot(np.log10(1+r),v,**style)
   xx=[0,3,24,120,360]
   ax.set_xlim(-.055,np.log10(361)+.072)
   ax.set_xticks(np.log10(1+np.array(xx)),[str(a)for a in xx] if xi else ['']*len(xx))
   m,M=min(lines),max(lines);gap=max(M-m,.015)
   if logvar and M/m>8 and not paper:
    from matplotlib.ticker import FixedLocator,NullLocator
    ax.set_yscale('log')
    u,l=M*1.13,m*.895;ax.set_ylim(l,u)
    ds=[t*10.**k for k in range(-4,4) for t in [1,2,5]if l<t*10.**k<u]
    if len(ds)>5:ds=ds[::2]
    ax.yaxis.set_minor_locator(NullLocator());ax.set_yticks(ds,[fp(w) for w in ds])
   else:
    ax.set_ylim(max(0.,m-gap*.09),min(100.,M+gap*.109) if pp else M+gap*.109)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3 if paper else 4,steps=[1,2,5,10]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:fp(v)))
   if not ti:textfig(fig,.261,by+(.442 if paper else .549),MLAB[xi],9.2,rotation=90,fontweight='bold')
 metric={'test_acc':'Test accuracy (%)','train_ce':'Training cross-entropy','test_ce':'Test cross-entropy','test_f1':'Test macro-F1 (%)','val_acc':'Validation accuracy (%)'}[var]
 textfig(fig,.075,1.437 if paper else 1.65,metric,9.4,rotation=90)
 textfig(fig,3.772,.073,'Communication round',9.3)
 end(fig,name)

def forest(protocol,method='fedtwincast',metric='acc'):
 # The six named controls come first. Zero is the common null effect.
 source='paired_'+protocol+'_contrasts'
 ref=['ffa','flex','rot','fedex','fedotab','fedsb','avg','right']
 if protocol=='cap':ref.append('fedtwincast')
 assert len(query(source,variant=method))==6*len(ref)
 keys={'acc':('Accuracy difference (pp)','higher'),'macro_f1':('Macro-F1 difference (pp)','higher'),'ce':('Cross-entropy difference','lower')}
 title,key=keys[metric]
 f=figure(3.78 if len(ref)==8 else 4.05)
 height=1.30 if len(ref)==8 else 1.431
 mark=K[method][1]
 att=('crossed_lo','crossed_hi')if metric=='acc'else(metric+'_lo',metric+'_hi')
 xcoords=[1.09,3.136,5.176]
 def pick(x,t,m):
  row=one(source,variant=method,model=x,task=t,method=m)
  num=float(row[metric]);lo,hi=[float(row[k]) for k in att]
  return row,num,lo,hi
 for ti,t in enumerate(jobs):
  vals=np.asarray([pick(x,t,m)[1:] for x in MODELS for m in ref])
  low=min(vals.min(),0.);high=max(vals.max(),0.)
  margin=max((high-low)*.105,.00001)
  for xi,x in enumerate(MODELS):
   col=xcoords[ti];bottom=.426+(height+.405)*(1-xi)
   panel=ti+3*xi
   ax=axis(f,col,col+1.867,bottom,bottom+height,grid='x')
   ax.set_xlim(low-margin,high+margin);ax.set_ylim(-.56,len(ref)-.44)
   ax.tick_params(axis='y',length=0,pad=3)
   ax.set_yticks(range(len(ref)),[K[m][3] for m in ref[::-1]] if ti==0 else ['']*len(ref))
   ax.axhline(len(ref)-6.5,c='#9AABBA',lw=.6,zorder=1.6)
   ax.axvline(0,c='#222A34',lw=.87,zorder=2)
   ax.xaxis.set_major_locator(MaxNLocator(nbins=4,steps=[1,2,2.5,5,10]))
   ax.xaxis.set_major_formatter(FuncFormatter(lambda v,pos:fp(v) if metric!='ce' or abs(v)>.0999 else f'{v:.3f}'.rstrip('0').rstrip('.').replace('-','\N{MINUS SIGN}')))
   plain(ax)
   ax.set_title(prefix(panel)+task_labels[ti]+'  '+MLAB[xi],fontsize=9.25,fontweight='bold',pad=2.25)
   for j,m in enumerate(ref[::-1]):
    row,num,lo,hi=pick(x,t,m)
    point(prefix(panel)[1],method,source,row,num,j,lo,hi,FTC,m,metric,'')
    ax.hlines(j,lo,hi,color=FTC,lw=1.12,zorder=3)
    ax.vlines([lo,hi],j-.119,j+.119,color=FTC,lw=.75,zorder=3)
    ax.plot(num,j,ls='none',marker=mark,ms=3.6,mec=FTC,mfc=FTC if m in ref[:6] else 'white',markeredgewidth=.84,zorder=4)
 textfig(f,4.076,.083,title+'   ('+('FedTwinCast' if method=='fedtwincast' else 'FTC-R4')+' \N{MINUS SIGN} comparator)',9.1)
 end(f,'contrast_'+protocol+'_'+method+'_'+metric)


K['mixed']=('#4881AB','D',(0,(3,2)),'FTC + projection','#D6E9F4','..')
def newlabels(tab):
 return [(Patch(facecolor=K[m][4],edgecolor=K[m][0],hatch=K[m][5],lw=.69),name)for m,name in tab]
def limitlabel(ax,p,t,x):
 plain(ax)
 ax.set_title(prefix(p)+task_labels[jobs.index(t)]+'   '+MLAB[MODELS.index(x)],fontsize=9.45,fontweight='bold',pad=2.7)
def band_plot():
 z='bands_summary'
 f=figure(3.83)
 tab=[('fedtwincast','FedTwinCast'),('local_projection','Local projection'),('mixed','FTC + projection'),
      ('active_bands','Active groups'),('band_copy','Bands only'),('band_joint','FTC + bands')]
 legend(f,newlabels(tab),3.65,3.616,fontsize=8.8,cols=3,handle=1.69,sep=2.55)
 tx=np.arange(4)
 lnk=['gnb','cell25','cell30','cell40']
 for j,t in enumerate(jobs):
  for i,x in enumerate(MODELS):
   num=j+i*3
   xl=.486+2.269*j;yb=1.974-1.544*i
   ax=axis(f,xl,xl+2.,yb,yb+1.114)
   limitlabel(ax,num,t,x)
   bars=[]
   for rj,(m,_) in enumerate(tab):
    rows=[one(z,model=x,task=t,method=m,link=l)for l in lnk]
    val,lo,hi=np.array([[float(r[a])for r in rows] for a in ('saving','saving_lo','saving_hi')])
    bars+=hi.tolist()
    px=tx+(rj-2.5)*.135
    for q,pp,v,c0,c1 in zip(rows,px,val,lo,hi):
     point(prefix(num)[1],m,z,q,pp,v,c0,c1,K[m][0],q['link'],'link','saving')
    ax.bar(px,val,width=.126,edgecolor=K[m][0],facecolor=K[m][4],hatch=K[m][5],lw=.54,zorder=3)
    ax.vlines(px,lo,hi,color='#172436',lw=.57,zorder=4)
    for a in (lo,hi):ax.hlines(a,px-.033,px+.033,color='#172436',lw=.55,zorder=4)
   ax.set_ylim(0,1.079*max(bars));ax.set_xlim(-.514,3.52)
   ax.yaxis.set_major_locator(MaxNLocator(4,steps=[1,2,5,10]))
   ax.yaxis.set_major_formatter(FuncFormatter(lambda z,_:fp(z)))
   ax.set_xticks(tx,['5G','25','30','40']);ax.tick_params(axis='x',pad=1)
   if j==0:ax.set_ylabel('Error reduction (%)',fontsize=8.7,labelpad=1.4)
 textfig(f,3.693,.083,'5G at 8 ms and cellular traces at 25, 30 and 40 ms',9.)
 end(f,'fixed_labels')


def commonrounds(hold='plateau',level=90,extra=False):
 # Separate stationarity from achieving a useful validation target.
 assert hold in ['plateau','target','cost']
 src='quality_plateau' if hold=='plateau' else 'quality_entry'
 col={'target':'sustained','plateau':'stable','cost':'total'}[hold]
 if extra:src='evo_targets'
 focus=ALT if extra else MN
 ht=2.47
 f=figure(ht)
 names={'plateau':'First sustained stabilization (round)','target':f'Round at {level}% of the validation gain of Full B','cost':f'Communication at {level}% of the validation gain (MB)'}
 items=[(Line2D([],[],ls='',color=BLACK,marker='o',ms=4,mfc='white',mew=.9),'1.5B'),
        (Line2D([],[],ls='',color=BLACK,marker='s',ms=3.6,mfc=BLACK,mew=.6),'3B')]
 no=False
 cols=[1.02,3.07,5.12]
 for j,t in enumerate(jobs):
  ax=axis(f,cols[j],cols[j]+1.84,.49,2.068,grid='x')
  plain(ax);ax.set_title(prefix(j)+task_labels[j],fontsize=9.5,fontweight='bold',pad=2)
  ax.set_ylim(-.55,len(focus)-.42)
  ax.tick_params(axis='y',length=0,pad=3)
  ax.set_yticks(range(len(focus)),[K[m][3] for m in focus[::-1]] if not j else ['']*len(focus))
  if not j:
   for a,m in zip(ax.get_yticklabels(),focus[::-1]):
    if m in ('fedtwincast','low','shaped'):a.set_color(FTC);a.set_fontweight('bold')
  miss=413 if hold!='cost' else 4.
  for i,m in enumerate(focus[::-1]):
   c=K[m][0];links=[]
   for r,x in enumerate(MODELS):
    args={} if hold=='plateau' and not extra else {'level':level}
    row=one(src,model=x,task=t,method=m,**args)
    if not extra and hold!='plateau' and not int(row['defined']):raise ArithmeticError((x,t,m))
    val=row[col]
    if val:
     amt=float(val)
     vp=np.log10(amt/1e6) if hold=='cost' else amt
     links.append(vp)
    else:
     no=True;vp=miss
    py=i+(.124 if not r else -.124)
    point(prefix(j)[1],m,src,row,vp,py,'','',c,x+(' censored' if not val else ' observed'),col,'method')
    ax.plot(vp,py,ls='none',color=c,marker=mk[r],ms=3.96 if not r else 3.17,markeredgewidth=.78,mfc='white' if r==0 else c,zorder=4)
   if len(links)==2:ax.plot(links,[i+.124,i-.124],c=c,lw=.65,alpha=.66,zorder=3)
  ax.axhline(1.5,c='#91A1B0',lw=.5)
  if hold=='cost':ticks=[0,1,2,3];dx=.16
  elif hold=='target':ticks=[0,90,180,270,360];dx=20
  else:ticks=[120,180,240,300,360];dx=18
  # An empty last category is hidden after evaluating all panels.
  ax._sites=(ticks,dx)
 for ax in f.axes:
  ticks,dx=ax._sites
  labels=[str(int(10**k)) if hold=='cost' else str(k)for k in ticks]
  if no:
   ax.axvline((ticks[-1]+miss)/2,c='#94A1AC',lw=.58,zorder=1)
   ticks+=[miss];labels+=['NR']
  ax.set_xticks(ticks,labels)
  ax.set_xlim(ticks[0]-dx,ticks[-1]+dx*1.3)
 if no:items.append((Line2D([],[],alpha=0),'NR = not reached'))
 legend(f,items,3.96,2.374,fontsize=8.75,handle=1.1,sep=1.45)
 textfig(f,3.967,.098,names[hold],9.4)
 end(f,('evo_' if extra else 'shared_')+hold+(''if hold=='plateau' else str(level)))


K.update({'rs3':('#9D512F','^',(0,(3,1.5,1,1.5)),'Fed-SB, RS(10,3)','#E7BCAF','///'),
 'rs6':('#58659B','D',(0,(3,1.5)),'Fed-SB, RS(10,6)','#C1C9E7','xx')})
def airtime(mode='original',metric='acc',relative=False):
 assert mode in ('original','shared','low','shaped')
 rel={'acc':'accuracy','ce':'ce','f1':'macro'}[metric]
 selfcode=mode if mode in ('low','shaped') else 'fedtwincast'
 label0=K[selfcode][3]
 src1=mode+'_radio_curves'
 src2='coded_'+('shared_'+mode if mode in ('low','shaped') else mode)+'_curves'
 nm='wireless_'+mode+'_'+metric+('_gap' if relative else '')
 f=figure(3.49)
 kk=['rs6','rs3']+([] if relative else [selfcode])
 sty={key:marker(key,(j*3)%8,8) for j,key in enumerate(kk)}
 if not relative:
  sty[selfcode].update(dict(ls='-',lw=1.22,mfc=FTC,marker='o',zorder=6))
  sty[selfcode].pop('markerfacecolor')
 items=[]
 for tag in kk:
  kw=dict(sty[tag]);kw.pop('markevery')
  items.append((Line2D([],[],**kw),K[tag][3]))
 if relative:items.insert(0,(Line2D([],[],lw=.87,c=BLACK),label0+' minus'))
 legend(f,items,3.839,3.365,fontsize=9.3,handle=2.2,sep=1.8)
 yf={'acc':'Accuracy (%)','f1':'Macro-F1 (%)','ce':'Cross-entropy'}
 for j,t in enumerate(jobs):
  for r,x in enumerate(MODELS):
   panel=r*3+j
   xl=.596+j*2.259;by=1.872-1.421*r
   a=axis(f,xl,xl+1.828,by,by+1.101,grid='y')
   limitlabel(a,panel,t,x)
   z=query(src1,model=x,task=t,method='fedtwincast',split='test')
   traces=[];vals=[]
   if relative:a.axhline(0,c='#526472',lw=.67,zorder=1.7)
   for tag in kk:
    code=int(tag[-1]) if tag.startswith('rs') else None
    col=metric+('_diff' if relative else '') if code else rel
    src=src2 if code else src1
    rows=query(src2,model=x,task=t,k=code) if code else z
    assert len(rows)==len(z)==66
    for b,q in zip(z,rows):
     assert b['round']==q['round']
     if code:assert abs(float(b[rel])-float(q[metric])-float(q[metric+'_diff']))<1.e-8
    xx=np.array([float(b['round']) for b in rows])
    yy=np.array([float(q[col]) for q in rows])
    lo=np.array([float(q[col+'_lo']) for q in rows])
    hi=np.array([float(q[col+'_hi']) for q in rows])
    for q,time,value,v0,v1 in zip(rows,xx,yy,lo,hi):
     point(prefix(panel)[1],tag,src,q,time,value,v0,v1,K[tag][0],label0+' minus reference' if relative else 'pointwise mean','round',col)
    vals.extend(hi if relative else yy);vals.extend(lo if relative else yy)
    xp=np.log10(xx+1)
    if relative:a.fill_between(xp,lo,hi,facecolor=K[tag][0],alpha=.106,linewidth=0)
    a.plot(xp,yy,**sty[tag])
   vmin=min(vals);vmax=max(vals)
   if relative:vmin=min(0,vmin);vmax=max(0,vmax)
   span=max(vmax-vmin,.005);a.set_ylim(vmin-span*.07,vmax+span*.09)
   a.yaxis.set_major_locator(MaxNLocator(4,steps=[1,2,5,10]))
   a.yaxis.set_major_formatter(FuncFormatter(lambda num,p:fp(num) if metric!='ce' or span>.08 else f'{num:.3f}'.rstrip('0').rstrip('.').replace('-','\N{MINUS SIGN}')))
   ticks=[0,3,24,120,360];a.set_xlim(-.05,np.log10(361)+.07)
   a.set_xticks(np.log10(np.array(ticks)+1.),[str(w)for w in ticks] if r else ['']*len(ticks))
   if r:textfig(f,xl+.914,.083,'Communication round',9.25)
   if not j:
    stat=(('Accuracy gap (pp)' if metric=='acc' else 'Difference')if relative else yf[metric])
    textfig(f,.084,by+.555,stat,8.9,rotation=90)
 end(f,nm)
def wirebench(mode='original'):
 source=mode+'_radio_metrics'
 f=figure(2.034)
 keys=['mean','full','singleton','fedtwincast']
 legend(f,newlabels([(k,K[k][3]) for k in keys]),3.67,1.911,fontsize=8.95,handle=1.54,cols=4,sep=1.65)
 for j,field in enumerate(['harmed','ever_harm','safe']):
  x0=.492+2.262*j
  a=axis(f,x0,x0+1.932,.491,1.728)
  plain(a);x=np.arange(6);highest=0.
  for k,key in enumerate(keys):
   actual=[];xx=x+(k-1.5)*.206
   for site in range(6):
    size=MODELS[site//3];t=jobs[site%3]
    q=one(source,model=size,task=t,method=key)
    if field=='safe':
     group=query(mode+'_radio_paths',model=size,task=t,method=key)
     assert len(group)==int(q['paths'])
     u=100.*sum(int(r['better'])>0 and not int(r['worse']) for r in group)/len(group)
    else:
     u=float(q[field])
     if field=='ever_harm':u=u*100/int(q['paths'])
    actual.append(u)
    if field=='safe':
     point(prefix(j)[1],key,mode+'_radio_paths',group,xx[site],u,'','',K[key][0],size+' '+t+' paths with better>0 and worse=0','condition',field)
    else:point(prefix(j)[1],key,source,q,xx[site],u,'','',K[key][0],size+' '+t,'condition',field)
   data0=np.array(actual)
   yp=np.log10(1.+data0) if not j else data0
   highest=max(highest,max(yp))
   a.bar(xx,yp,width=.187,**bar(key))
   for px,yy in zip(xx,yp):
    if yy==0:a.plot([px],[.005],marker='o',c=K[key][0],mfc='white',mew=.82,ms=2.55,zorder=5,clip_on=False)
  a.axvline(2.5,c='#8494A7',lw=.56,zorder=2)
  a.set_xticks(x,['M','C','B']*2)
  a.set_xlim(-.56,5.56)
  a.tick_params(axis='x',pad=1)
  if not j:
   ticks=np.array([0,10,100,1000,10000]);a.set_yticks(np.log10(1+ticks),['0','10','100','1,000','10,000'])
   a.set_ylim(0,math.ceil(highest+.15))
  else:
   a.yaxis.set_major_locator(MaxNLocator(4,steps=[1,2,5,10]))
   a.set_ylim(0,min(103,highest*1.096))
  for dx,txt in zip([.49,1.442],MLAB):textfig(f,x0+dx,.231,txt,8.6)
  cap(f,j,x0+1.,['Harmful updates','Paths with harm (%)','Helped, never hurt (%)'],.081,9.15)
 end(f,'harm_'+mode)


def frontier(sensitivity=False):
 # One dot per architecture and task; all intervals use paired seed and
 # test-example resampling with a new maximum inside every draw.
 data0=['paired_original_envelope', 'paired_shared_envelope','augmented_cap_envelope']
 modes=['fedtwincast','fedtwincast','low']
 names=['Original readout','Shared readout','Total byte limit']
 if sensitivity:
  data0[0]='paired_shared_envelope';data0[1]='paired_shared_envelope'
  modes[0]='low';modes[1]='fedtwincast';names=['Rank 4','Full upload','Total byte limit']
 f=figure(1.964)
 order=[(x,t) for t in jobs for x in MODELS]
 ys=np.array([5.6,4.8,3.2,2.4,.8,.0])
 for j,(src,var) in enumerate(zip(data0,modes)):
  left=1.26+j*1.934
  ax=axis(f,left,left+1.771,.47,1.685,grid='x')
  plain(ax);ax.set_title(prefix(j)+names[j],fontsize=9.36,fontweight='bold',pad=2.8)
  ax.set_yticks(ys,[label(u) for u in order]if not j else ['']*6)
  ax.set_ylim(-.548,6.148);ax.tick_params(axis='y',length=0,pad=3.5)
  pos=[]
  for h in [4.,1.6]:ax.axhline(h,color='#BBC3CC',lw=.52,zorder=1)
  ax.axvline(0,color=BLACK,lw=.75,zorder=2)
  for r,(x,t) in enumerate(order):
   u=one(src,model=x,task=t,scope='named',variant=var)
   delta=float(u['acc_margin']);left0=float(u['maxgap_lo']);right0=float(u['maxgap_hi'])
   assert abs(delta-(float(u['acc'])-float(u['acc_best'])))<1.e-10
   pos.extend([delta,left0,right0,0.])
   point(prefix(j)[1],var,src,u,delta,ys[r],left0,right0,FTC,x+' '+t+' vs '+u['acc_ref'],'acc_margin','pair')
   ax.hlines(ys[r],left0,right0,lw=.99,zorder=3,color=FTC)
   ax.vlines([left0,right0],ys[r]-.13,ys[r]+.13,lw=.72,color=FTC,zorder=3)
   ax.plot(delta,ys[r],marker=mk[r%2],ms=4.1 if not r%2 else 3.5,ls='',mfc='white'if not r%2 else FTC,mec=FTC,mew=1.,zorder=4)
  low,high=min(pos),max(pos);w=max(.05,high-low)
  ax.set_xlim(low-.104*w,high+.104*w)
  ax.xaxis.set_major_locator(MaxNLocator(4,steps=[1,2,5,10]));ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:fp(x)))
 textfig(f,4.06,.105,'Accuracy relative to the strongest baseline (percentage points)',9.33)
 end(f,'frontier_width' if sensitivity else 'frontier')

if __name__=='__main__':
 for name in sys.argv[1:]:
  if name.startswith('contrast:'):forest(*name.split(':')[1:])
  if name.startswith('air:'):
   mode=name.split(':')[1]
   wirebench(mode)
   for k in ['acc','f1','ce']:airtime(mode,k)
   airtime(mode,'acc',True)
  if name=='frontier':frontier();frontier(True)
  if name=='rounds':
   for m in ('plateau','target','cost'):commonrounds(m)
  if name=='fixed':band_plot()
  if name=='attribute':explainer()
  if name=='paper':
   for field in ['test_acc','train_ce']:learner(field,'paper_'+field,paper=True)
  if name=='expanded':
   for field in ['test_acc','test_f1','test_ce','train_ce','val_acc']:learner(field,'evo_'+field,extra=True)
   for m in ('plateau','target','cost'):commonrounds(m,extra=True)
  if name=='learning':
   for field in ['test_acc','test_f1','test_ce','train_ce','val_acc']:learner(field,'shared_'+field)
