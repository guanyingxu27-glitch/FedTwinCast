"""Break-even charges for protocol components with no published message length.
No control traffic is invented. Do not extrapolate a learning curve beyond a
measured integral round; report the first budget at which this could happen.
"""
from review_clients import *
D=Z/'results/analysis'
def services():
 s=pd.read_csv(A/'service_all.csv')
 s=s.loc[(s.family.isin(['cell20','cell25','cell30','cell40','cell50','gnb']))&(s.n==24)&(s.cap==128)].copy()
 assert len(s)==(15+5*6)*23 and s.feasible.all()
 s['full_cost']=(8432+s.raw_wire)*24
 s['difference_B']=s.full_cost-s.cum_system
 s['ack_margin_B']=s.cap-s.ack_payload
 s['feedback_premium_B']=s.cum_system-8432*24
 assert np.all(s.cum_feedback==s.feedback_premium_B)
 assert s.full_cost.min()==s.full_cost.max()==227664
 s['latest_strict_saving_B']=s.difference_B-1
 x=s[(s.family=='cell30')&(s.tau==12)]
 d=pd.read_csv(A/'cell_ledger.csv')
 assert np.array_equal(sorted(x.difference_B),sorted(d.save_vs_full))
 # Integer break-even. A non-positive margin means that even zero control
 # overhead gives no strict saving. 'all' averages all 23 observed request times.
 r=[]
 for timing,y in [('12',s[s.tau==12]),('all',s)]:
  for family,g in y.groupby('family'):
   u=g.difference_B
   r.append(dict(family=family,request=timing,n=len(g),full=g.full_cost.mean(),
       paid=g.cum_system.mean(),minimum_gain_B=u.min(),mean_gain_B=u.mean(),maximum_gain_B=u.max(),
       latest_all_strict_B=u.min()-1,latest_mean_strict_B=(int(u.sum())-1)//len(g),wins=(u>0).sum(),ties=(u==0).sum(),losses=(u<0).sum()))
 u=pd.DataFrame(r);print(u[u.request=='12'].round(3).to_string(index=False))
 save(u,'control_thresholds');save(s,'control_profiles')
def endpoints():
 data=pd.read_csv(Z/'tables/readout/delivery_seeds.csv')
 y=data[(data.band=='wide')&(data.method!='shaped')].copy()
 assert len(y)==1296 and y.ack.eq(0).all()and y.method.nunique()==18
 lookup=set(y.sha);assert len(lookup)==len(y)
 n={}
 for root,pat in [('delta_transport','*/*/*/*/held/*.npz'),('seed_delivery','*/*/wide/*.npz'),('totalcap','*/*/held/*.npz'),('half_sb','*/*/held/*.npz')]:
  for p in (D/root).glob(pat):
   k=digest(p.read_bytes())
   if k not in lookup:continue
   assert k not in n
   with np.load(p,allow_pickle=False)as u:
    z=np.atleast_2d(u['cost'])
    if root=='half_sb':
     assert (np.diff(z[:,8])==19440).all() and z.shape[0]==u['ticks'][-1]
     over=int(z[-1,8])+19440 # 8 uploads, 1 broadcast, each 2048 + 2*56 B
     method='fedsb16';r=len(z);model=str(u['size'])
    elif root=='totalcap':
     over=int(u['next_cost'][8]);method=str(u['method'])+'32';model=str(u['size']);r=int(u['stop'])
    else:
     over=int(u['over']);r=len(z);model=str(u['model']);method=str(u['method'])+str(int(u['bits']))
    assert z[-1,8]<=int(u['cap'])<over and np.all(z[:,4:8].sum(1)==z[:,8])
    n[k]=(over,int(u['cap']),int(z[-1,8]),r,int(u['seed']),model,str(u['task']),method,p.relative_to(D).as_posix())
 assert len(n)==len(y),(len(n),len(y))
 v=pd.DataFrame.from_dict(n,orient='index',columns=['next_total','cap','total','round','seed','model','task','method','record'])
 m=v.rename_axis('sha').reset_index().merge(y,on=['sha','cap','total','round','seed','model','task','method'],validate='one_to_one')
 assert len(m)==1296
 m['additional_B']=m.next_total-m.cap
 assert m.additional_B.min()>0
 save(m,'control_per_round')
 s=m.groupby(['cohort','model','task'],as_index=False).agg(min_B=('additional_B','min'),runs=('method','size'))
 assert s.runs.eq(108).all()
 z=m.merge(s,on=['cohort','model','task'])
 p=z[z.min_B==z.additional_B].groupby(['cohort','model','task','method','round'],as_index=False).agg(min_B=('min_B','first'),at_threshold=('seed','size'))
 save(p,'control_first_change')
 print(p.to_string(index=False))
if __name__=='__main__':services();endpoints()
