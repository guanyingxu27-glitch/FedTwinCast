"""Same test shards on two link panels and one-process receiver timings."""
from review_figures import *
def links():
 s=read('channel_response');kl=['cell','gnb']
 series=[('cell','q15'),('cell','q30'),('gnb','q15'),('gnb','q30')]
 f=canvas(2.34)
 for j,how in enumerate(['all','both']):
  a=panel(f,.162+j*.431,.225,.386,.585,zero=True)
  rows(a,['Cell, 1.5B','Cell, 3B','5G, 1.5B','5G, 3B'],not j)
  a.axhspan(1.5,3.5,fc=A,ec='none',zorder=0)
  for i,(h,q)in enumerate(series):
   r=one(s[(s.channel==h)&(s.scope==how)&(s.model==q)])
   band(a,np.array([r.delta]),[i-.13],np.array([r.ci_low]),np.array([r.ci_high]),C,'o')
   a.plot([r.link_min,r.link_max],[i+.15]*2,color=T,marker='|',lw=1.15,mew=.85,ms=4)
  if j==0:
   a.set_xlim(-2.2,2.2);a.set_xticks([-2,-1,0,1,2])
  else:
   a.set_xlim(-2.4,5.5);a.set_xticks([-2,0,2,4])
  assert s.loc[s.scope==how,['ci_low','link_min']].min().min()>=a.get_xlim()[0]
  assert s.loc[s.scope==how,['ci_high','link_max']].max().max()<=a.get_xlim()[1]
  a.set_xlabel('Drop-rate difference (pp)')
  axis_label(a,['(a) All deliveries','(b) Both reduced error'][j])
 key(f,[marker(C,'o','FedTwinCast minus local projection (95% CI)'),marker(T,'|','Leave-one-profile-out range')],2,.999)
 export(f,'R38-Links')
def rx():
 d=read('receiver_summary');placements=[('q15','reference'),('q30','reference'),('q15','shared'),('q30','shared')]
 f=canvas(2.37)
 for n,k in enumerate(['median_ms','p95_ms']):
  a=panel(f,.172+.423*n,.218,.378,.596)
  rows(a,['1.5B, ref.','3B, ref.','1.5B, fused','3B, fused'],not n)
  a.axhspan(1.5,3.5,fc=A,ec='none',zorder=0)
  for ix,(model,impl)in enumerate(placements):
   u=d[(d.model==model)&(d.layout==impl)].set_index('method');assert len(u)==3 and u.n.min()==2592
   for i,(m,c,mk)in enumerate([('baseline',S,'s'),(loc,T,'^'),(FTC,C,'o')]):
    x=u.loc[m,k];y=ix+.223*(i-1)
    a.hlines(y,0,x,colors=c,lw=.9,zorder=2)
    a.plot(x,y,marker=mk,mec=c,mfc=c if c==C else 'white',mew=.87,ms=4.05,zorder=3)
  lim=int(np.ceil(d[['median_ms','p95_ms']].to_numpy().max()*1.05))
  a.set_xticks(np.arange(lim+1));a.set_xlim(0,lim+.075)
  a.set_xlabel('Decode time (ms)')
  axis_label(a,['(a) Median','(b) 95th percentile'][n])
 key(f,[marker(S,'s','Original',False),marker(T,'^','Local projection',False),marker(C,'o','FedTwinCast')],3,.999)
 export(f,'R37-Receivers')
if __name__=='__main__':
 links()
 if '--links' not in sys.argv:rx()
