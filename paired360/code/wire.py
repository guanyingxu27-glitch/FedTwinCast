if not __debug__:raise SystemExit('Run with assertions enabled')
import itertools,json,sys
import numpy as np,pandas as pd
from pathlib import Path
root=Path(__file__).resolve().parents[1]
interim='--interim'in sys.argv
T=root/('work/diagnostics'if interim else 'tables')
T.mkdir(parents=True,exist_ok=True)
with np.load(root/'evidence/masks360.npz') as f:
 air=f['observed'];hw=f['hardware'];subjects=f['ids']
lost=3600-air.sum(axis=(2,3)).astype(int)
band=np.minimum(3,lost//900)
name=['lt25','25to50','50to75','ge75']
policies=['Original','Single','FedTwinCast','Local projection']
df=[];counts=[]
for panel in range(15):
 for c in range(24):
  counts.append(dict(panel=panel,client=c,stream=int(subjects[panel,c]),hardware=hw[panel].split('_')[0],lost=lost[panel,c],level=name[band[panel,c]],
                loss_pct=lost[panel,c]/36,all_lost=int((air[panel,c].sum(1)==0).sum()),all_received=int((air[panel,c].sum(1)==10).sum())))
pd.DataFrame(counts).to_csv(T/'radio_links.csv',index=False)
for p in sorted((root/'work').glob('q*_*.npz')):
 size,task,sd,ip=p.stem.split('_');panel=int(ip)
 with np.load(p)as z:
  hits=z['hits'].astype('i4');n=z['n'].astype('i4');pos=z['fix'];neg=z['add']
 rfile=root/'evidence/results'/size/task/f's{sd}_p{ip}.npz'
 with np.load(rfile)as f:ce=f['ce'];loss=f['loss']
 dx=hits-hits[:,:1]
 for win,t0,t1 in [('before',0,13),('active',13,360)]:
  sl=slice(t0,t1)
  total=hits[sl].sum(0);diff=dx[sl]
  miss=np.maximum(-diff,0);helpful=np.maximum(diff,0)
  count=(diff<0).sum(0);up=(diff>0).sum(0)
  paramgain=loss[sl]<loss[sl,:1];paramdamage=loss[sl]>loss[sl,:1]
  selected=paramgain[:,2]
  z=ce[sl].sum(0);qa=pos[sl].sum(0);qb=neg[sl].sum(0)
  for j in (1,3):
   dif=hits[sl,2]-hits[sl,j]
   for c in range(24):
    def pack(arr):return int(arr[:,c].sum())
    below=diff[:,2,c]<0;other=diff[:,j,c]<0
    dyn=diff[:,2,c];ref=diff[:,j,c]
    first=selected[:,c];second=paramgain[:,j,c]
    q=total[2,c]-total[j,c];m=qa[j,c]-qb[j,c]
    assert q==m and q==helpful[ :,2,c].sum()-helpful[:,j,c].sum()+miss[:,j,c].sum()-miss[:,2,c].sum()
    df.append((size,task,int(sd),panel,c,name[band[panel,c]],win,policies[j],t1-t0,int(n[c])*(t1-t0),q,qa[j,c],qb[j,c],
      z[j,c]-z[2,c],count[2,c],count[j,c],up[2,c],up[j,c],int((other&~below).sum()),int((below&~other).sum()),
      int(miss[:,2,c].sum()),int(miss[:,j,c].sum()),int(helpful[:,2,c].sum()),int(helpful[:,j,c].sum()),
      pack(paramdamage[:,j]),int(first.sum()),int(second.sum()),int((first&second).sum()),
      int(dif[:,c][first&second].sum()),int(dif[:,c][~first&second].sum()),int(dif[:,c][first&~second].sum()),int(dif[:,c][~first&~second].sum()),
      int((dyn>ref).sum()),int((dyn<ref).sum()),int(np.maximum(0,ref-dyn).max()),int(np.maximum(0,dyn-ref).max()),int(n[c])))
cols='model task seed panel client level window vs exposures requests net fixed added saved_nll ftc_dec other_dec ftc_up other_up prevented new ftc_drop other_drop ftc_gain other_gain other_harm ftc_improved other_improved both net_both net_only_other net_only_ftc net_neither ftc_better ftc_worse worst_deficit best_gain n'.split()
d=pd.DataFrame(df,columns=cols)
assert (d.prevented-d.new==d.other_dec-d.ftc_dec).all()and (d.net==d.net_both+d.net_only_other+d.net_only_ftc+d.net_neither).all()
d.to_csv(T/'receiver_pairs.csv.gz',index=False,compression={'method':'gzip','mtime':0},float_format='%.12g')
y=d.groupby(cols[:6]+['vs'])[cols[8:-3]].sum().reset_index()
y['window']='full'
total=pd.concat([d,y],ignore_index=True)
total['net_positive']=total.net>0;total['net_negative']=total.net<0
sumcols=cols[8:-3]+['net_positive','net_negative']
def export(keys,filename):
 f=total.groupby(keys)[sumcols].sum().reset_index()
 f['pm']=1e6*f.net/f.requests
 f['loss_pp']=100*(f.other_dec-f.ftc_dec)/f.exposures
 f['nll']=f.saved_nll/f.requests
 f['saved_gross_pm']=1e6*(f.other_drop-f.ftc_drop)/f.requests
 f['forgone_gains_pm']=1e6*(f.other_gain-f.ftc_gain)/f.requests
 f.to_csv(T/filename,index=False,float_format='%.13g')
 return f
f=export(['window','level','vs'],'wire_groups.csv')
export(['window','model','task','level','vs'],'wire_cases.csv')
export(['window','panel','level','vs'],'wire_panels.csv')
tot=export(['window','vs'],'wire_totals.csv')
print(tot[['window','vs','net','other_dec','ftc_dec','prevented','new','ftc_drop','other_drop','ftc_gain','other_gain']].to_string(index=False))
if not interim:
 assert len(y)==25920
 df0=pd.read_csv(T/'long_total.csv')
 df1=pd.read_csv(T/'condition_pooled.csv',dtype={'level':str})
 for _,a in tot.iterrows():
  ref=df0[df0.method.eq(a.vs)&df0.window.eq(a.window)].iloc[0]
  assert a.net==ref.net and a.other_dec==ref.dec and a.other_drop==ref['drop'] and a.other_gain==ref.gain
  assert a.prevented==ref.from_down and a.new==ref.to_down and a.requests==ref.requests and a.other_harm==ref.harm
  assert a.fixed==ref.fixed and a.added==ref.added
 for _,g in f[f.window=='full'].iterrows():
  p=df1[df1.kind.eq('loss')&df1.level.eq(g.level)&df1.method.eq(g.vs)].iloc[0]
  assert p.net==g.net and p.exposure==g.exposures
 rng=np.random.default_rng(360190)
 sd=np.eye(6)[np.array(list(itertools.product(range(6),repeat=6)))].mean(1)
 s=rng.multinomial(6,np.full(6,1/6),size=10000)/6
 p=rng.multinomial(15,np.full(15,1/15),size=10000)/15
 mix=(s[:,:,None]*p[:,None,:]).reshape(10000,90)
 domains=pd.MultiIndex.from_product([range(62001,62007),range(15)],names=['seed','panel'])
 rows=[]
 for (win,lv,vs),g in total.groupby(['window','level','vs']):
  ct=g.groupby(['seed','panel'])[sumcols].sum().reindex(domains,fill_value=0)
  ct['d']=ct.other_dec-ct.ftc_dec
  ct['g']=ct.other_drop-ct.ftc_drop
  ct['u']=ct.other_gain-ct.ftc_gain
  for effect,numer,denom,factor in [('pm','net','requests',1e6),('drop_pp','d','exposures',100),('gross_pm','g','requests',1e6),('forgone_pm','u','requests',1e6),('saved_nll','saved_nll','requests',1)]:
   fr=ct[[numer,denom]].values
   joint=mix@fr
   valid=joint[joint[:,1]>0]
   seeds=sd@fr.reshape(6,15,2).sum(1)
   a,b=np.percentile(factor*seeds[:,0]/seeds[:,1],[2.5,97.5])
   c,e=np.percentile(factor*valid[:,0]/valid[:,1],[2.5,97.5])
   grouped=fr.reshape(6,15,2).sum(0)
   leave=grouped.sum(0)-grouped
   loo=factor*leave[:,0]/leave[:,1]
   rows.append(dict(window=win,level=lv,vs=vs,outcome=effect,estimate=factor*fr[:,0].sum()/fr[:,1].sum(),lo=a,hi=b,joint_lo=c,joint_hi=e,valid=len(valid),panels=int((grouped[:,1]>0).sum()),min_leave_out=loo.min(),max_leave_out=loo.max()))
 pd.DataFrame(rows).to_csv(T/'wire_ci.csv',index=False,float_format='%.13g')
