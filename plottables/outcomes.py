"""Per-training outcomes. Every glyph is a real paired run, never a smoothed rate."""
from impact import *
def observe():
 f=figure(3.985)
 styles=[('o',FTC,'All three metrics'),('D','white','Accuracy leads, at least one other does not'),('x','none','No accuracy lead')]
 items=[(Line2D([],[],marker=m,ms=4.8,ls='',mec=FTC,mew=.94,mfc=b,color=FTC),lab0)for m,b,lab0 in styles]
 legend(f,items,3.62,3.862,fontsize=9.25,handle=1.10,sep=1.76)
 for h,(cohort,nm) in enumerate([('initial','Initial'),('replicate','Repeat')]):
  for b,(band,kind) in enumerate([('fixed','360 rounds'),('wide','360-round cap'),('tight','lower cap')]):
   letter=prefix(h*3+b)
   x0=1.303+1.976*b;y0=2.112-1.68*h
   a=axis(f,x0,x0+1.794,y0,y0+1.225,grid=None)
   a.set_title(letter+nm+', '+kind,fontsize=9.32,fontweight='bold',pad=2.1)
   a.set_xlim(.5,6.5);a.set_xticks(list(range(1,7)))
   if not h:a.tick_params(axis='x',labelbottom=False)
   a.set_ylim(-.61,6.61)
   lab(a,Y0,[label(z)for z in ORDER] if not b else ['']*6)
   for gap in [1.75,4.25]:a.axhline(gap,c='#CBD5DB',lw=.52,zorder=1)
   for v in range(1,7):a.axvline(v,c='#D0D7E0',lw=.46,zorder=1,dashes=(1,2.3))
   for i,(x,t) in enumerate(ORDER):
    rows=sorted(query('strict_trials',cohort=cohort,band=band,model=x,task=t),key=lambda r:int(r['seed']))
    assert len(rows)==6
    for j,row in enumerate(rows,1):
     sy=0 if int(row['wins_all']) else (1 if int(row['acc_win'])else 2)
     m,fill,_=styles[sy]
     y=Y0[i]
     a.plot([j],[y],ls='',marker=m,color=FTC,mec=FTC,mew=1.13 if sy==2 else .92,ms=4.47 if sy else 4.17,mfc=fill,zorder=3)
     point(letter[1],'shaped','strict_trials',row,j,y,'','',FTC,cohort+' '+band+' '+x+' '+t+' '+m,'ordinal','individual')
 textfig(f,4.14,.096,'Training seed within cohort',9.55)
 end(f,'strict_seed_pairs')
def changes():
 def fetch(key,x,t):
  src='guard_envelope'
  row=one(src,scope=key,model=x,task=t)
  return src,'shifted',row,['margin','lower','upper'],'central',row['ref']
 orchard('guard_comparison',['six','all','reference','matched'],
   ['Six baselines','Including controls','FTC-R4+','Matched step'],fetch,
   'Accuracy difference at 360 rounds (percentage points)',2.104)
def gateplot():
 # Each set of six points is a paired check on the validation data.
 ds=['orientation_dev_grid','orientation_paired_grid']
 dev=query(ds[0]);meta=query(ds[1]);assert len(meta)==1 and dev[0]['spec']==meta[0]['spec']
 f=figure(2.426)
 legend(f,[(Line2D([],[],marker='o',ms=4.55,mfc=FTC,mec=FTC,ls=''),'Screen, 2 seeds'),
   (Line2D([],[],marker='s',ms=4.55,mfc='white',mec=FTC,ls=''),'Full delivery, 4 seeds')],3.87,2.308,
   fontsize=9.24,handle=1.02,sep=2.32)
 for i,(x0,col,title)in enumerate([(1.306,'margin','Accuracy (pp)'),(3.279,'f1_gap','Macro F1 (pp)'),(5.256,'loss_gap','Cross-entropy')]):
  letter=prefix(i)
  a=axis(f,x0,x0+1.758,.493,1.963,grid='x')
  plain(a);lab(a,Y0,[label(z)for z in ORDER] if not i else ['']*6)
  a.set_ylim(-.62,6.62);a.axvline(0,color=BLACK,lw=.7,zorder=2)
  a.set_title(letter+title,fontsize=9.45,fontweight='bold',pad=2.)
  for gap in [1.75,4.25]:a.axhline(gap,c='#CBD5DB',lw=.52,zorder=1)
  span=[0]
  for u,(x,t) in enumerate(ORDER):
   for h,g in enumerate(('dev','paired')):
    src='orientation_'+g+'_seeds'
    z=query(src,model=x,task=t,spec=meta[0]['spec'])
    assert len(z)==[2,4][h]
    delta=np.mean([float(b[col])for b in z])
    y=Y0[u]+[.184,-.184][h]
    span.append(delta)
    a.plot([delta],[y],ls='',marker='os'[h],ms=4.38 if h else 4.22,mfc='white' if h else FTC,mew=.90,mec=FTC,c=FTC,zorder=4)
    point(letter[1],'shaped',src,z,delta,y,'','',FTC,g+' '+meta[0]['spec']+' '+x+' '+t,col,'orient')
  trim(a,span);a.xaxis.set_major_locator(MaxNLocator(nbins=4,steps=[1,2,2.5,5,10]))
 textfig(f,4.14,.094,'Validation change relative to the original setting',9.4)
 end(f,'orientation_check')
if __name__=='__main__':
 for k in sys.argv[1:]:
  {'strict':observe,'guard':changes,'gate':gateplot}[k]()
