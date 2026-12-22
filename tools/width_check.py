"""Validation-only experiment. Fixed learning rate, full downlink, paired seeds."""
import numpy as np, argparse, itertools
from pathlib import Path
from shape_check import sha,get,table
from verify import scorecheck, SPEC, padded
def check(root,out,scan):
 choice=[(2,1),(4,1),(2,2),(4,2),(5,2)]
 rows=[];summary=[];bases={};codes={};rate=.004
 vals={}
 for x,t in itertools.product(('q15','q30'),('massive','clinc','banking')):
  for k,bits in choice:
   label=f'r{k}b{bits}'
   amt=k*(64+256*bits+64)
   freq=padded(amt)
   for sd in range(62001,62007):
    orig=(k,bits)==(4,2)
    name='c0' if orig else label
    p=root/('rankdev' if orig else 'upload_width')/x/t/str(sd)/(name+'.npz')
    if scan and not p.with_suffix('.json').is_file():continue
    q=get(p.with_suffix('.json'))
    assert (q['model'],q['task'],q['seed'],q['trial'],q['lr'])==(x,t,sd,name,rate)
    assert q['spec']==dict(k=k,bits=bits,residual=1.)
    assert q['sha']==sha(p) and q['uplink_bytes']==amt and q['basis_bytes']==0
    for f,d in q['codes'].items():
     assert codes.setdefault(f,d)==d
    with np.load(p,allow_pickle=False) as a:
     assert set(a.files)=={'server','ticks','valid','vy','vpred','energy','uplink'}
     assert len(a['uplink'])==len(a['server'])==360
     assert np.isfinite(a['energy']).all() and a['energy'].shape==(360,5)
     assert np.array_equal(a['ticks'],[24,60,120,180,240,300,336,342,348,354,360])
     scorecheck(a['vy'],a['vpred'],a['valid'],SPEC[t][0])
     acc,f1,ce=a['valid'][-5:].mean(0)
     assert abs(q['performance']-acc)<1.e-12
     ctx=(q['roster'],a['vy'].tobytes())
     assert bases.setdefault((x,t,sd),ctx)==ctx
     _,total,res,rec,kept=np.sum(a['energy'],0)
     assert 0<kept<=total*1.00001 and res>=0 and rec>0
     row=dict(model=x,task=t,seed=sd,method=label,rank=k,bits=bits,rate=rate,
       bytes=amt,framed=freq,aggregate=360*8*freq,acc=100*acc,f1=100*f1,ce=ce,
       retained=kept/total,relative_residual=res/total,sha=q['sha'])
     vals[x,t,sd,label]=row
     rows.append(row)
   if scan:continue
   z=dict(model=x,task=t,method=label,rank=k,bits=bits,rate=rate,bytes=amt,framed=freq,aggregate=360*8*freq)
   for field in ('acc','f1','ce','retained','relative_residual'):
    v=[vals[x,t,sd,label][field] for sd in range(62001,62007)]
    z[field]=np.mean(v);z[field+'_sd']=np.std(v,ddof=1)
   summary.append(z)
 print('verified width',len(rows),'/180')
 if scan:return
 assert len(rows)==180 and len(bases)==36
 assert len(codes)>4 and {'rankpush.py','width.py','rankscan.py'}.issubset(codes)
 for q in rows:
  ref=vals[q['model'],q['task'],q['seed'],'r4b2']
  for k in ('acc','f1','ce'):q[k+'_diff']=q[k]-ref[k]
 for tag in sorted({z['method'] for z in summary}):
  sub=[r for r in rows if r['method']==tag]
  print(tag,sub[0]['framed'], np.round([np.mean([r[f] for r in sub]) for f in ('acc','f1','ce','acc_diff','relative_residual')],6))
 table(out/'width_seeds.csv',rows)
 table(out/'width_summary.csv',summary)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('root',type=Path);p.add_argument('out',type=Path)
 p.add_argument('--scan',action='store_true')
 a=p.parse_args();check(a.root,a.out,a.scan)
