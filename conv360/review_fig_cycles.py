"""Separate the independently measured reference replay from the AB/BA comparison."""
from review_figures import *
def breakdown():
 df=read('cycles')
 u=df.groupby(['model','phase']).mean(numeric_only=True).loc[[(s,p)for s in X for p in ['switch','later']]]
 u['trace']=u.complete_ms+u.ack_pack+u.ack_parse
 u['other']=u.packing+u.replay+u.fit
 q=df.groupby(['model','phase']).cycle_ms.quantile(.95).loc[u.index]
 f=canvas(2.37)
 a=panel(f,.139,.19,.837,.64,'x')
 lab=['1.5B, first','1.5B, later','3B, first','3B, later']
 rows(a,lab)
 y=np.arange(4);b=np.zeros(4)
 le=[]
 for m,n,c,h0,col in [('trace','Trace + ACK','#DFE5EC','','#55667B'),('state','State','#C5E3DE','///',T),('source','Base plan','#F2E1C5','',O),('test','Joint test',C,'',C),('other','Other','white','\\\\\\\\',S)]:
  a.barh(y,u[m],.56,left=b,color=c,ec=col,hatch=h0,lw=.66)
  le.append(Patch(label=n,fc=c,ec=col,hatch=h0,lw=.7))
  b+=u[m].to_numpy()
 np.testing.assert_allclose(b,u.cycle_ms)
 a.axvline(1000,color=R,ls=':',lw=1)
 a.plot(q,y,ls='none',marker='D',color='#16283A',ms=4.5)
 le.append(marker('#16283A','D','Total P95',True,'none'))
 a.set_xlim(-2,1103);a.set_xticks([0,200,400,600,800,1000]);a.set_xlabel('Time per version (ms)')
 key(f,le,6,.995)
 export(f,'R19-Components')
def timing():
 trials=[read(t+'_pairs')for t in ['overlap','isolated']]
 f=canvas(2.42)
 for j in range(4):
  sz=X[j//2];d=trials[j%2]
  a=panel(f,.092+j*.227,.19,.203,.6,'both')
  tab=d[d.model==sz];assert len(tab)==108
  a.plot([360,1360],[360,1360],lw=.8,ls='--',color=S)
  a.axhline(1000,lw=1,ls=':',color=R);a.axvline(1000,lw=1,ls=':',color=R)
  for tag,mark,style in [('serial','o','solid'),('threaded','^','open')]:
   z=tab[tab['first']==tag]
   a.scatter(z.serial_ms,z.paired_ms,fc=C if style=='solid' else 'none',ec='white'if style=='solid'else C,s=12.2,marker=mark,lw=.42 if style=='solid'else .67)
  assert tab[['serial_ms','paired_ms']].min().min()>370 and tab[['serial_ms','paired_ms']].max().max()<1350
  for v in [a.xaxis,a.yaxis]:v.set_ticks([400,700,1000,1300])
  if j==0:a.set_ylabel('Two cores (ms)')
  else:a.tick_params(axis='y',labelleft=False,length=0)
  a.tick_params(axis='x',labelsize=8.2)
  a.set_xlabel('One core (ms)')
  a.set_xlim(360,1360);a.set_ylim(360,1360)
  axis_label(a,sizes[j//2]+(', training' if not j%2 else ', no training'))
 key(f,[marker(C,'o','One core first',True,'none'),marker(C,'^','Two cores first',False,'none'),Line2D([],[],lw=.9,ls='--',color=S,label='Equal time'),Line2D([],[],lw=1,ls=':',color=R,label='1 s spacing')],4,.995)
 export(f,'R20-Overlap')
if __name__=='__main__':
 breakdown();timing()
