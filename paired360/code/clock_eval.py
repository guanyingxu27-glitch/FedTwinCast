if not __debug__:raise SystemExit('Run with assertions enabled')
import sys,json,hashlib,io
from pathlib import Path
import numpy as np,pandas as pd
base=Path(__file__).resolve().parents[1]
src=base/'code';data=base/'evidence';out=base/'tables'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(k,v,z=False):
 v.to_csv(out/(k+'.csv'+('.gz'if z else '')),index=False,float_format='%.12g',compression={'method':'gzip','mtime':0} if z else None)
def load(v,k):return pd.read_csv(io.BytesIO(v[k].tobytes()))
def check(v):return pd.read_csv(io.BytesIO(v.tobytes()))
def checks(k):
 meta=json.loads(k.with_suffix('.json').read_text())
 assert meta['sha']==sha(k)
 return meta
def together(v):return pd.concat(v,ignore_index=True)
def median(v,key):
 assert v.groupby(key).size().eq(3).all()
 return v.groupby(key,as_index=False)[[n for n in v if n.endswith('_ms')or n in ('screens','groups','peak_kib','mpfr','fills','packets','checks','tail','prepaid','load','loss_pct')]].median()
def compress(f,items,cols):
 records=[]
 for key,g in f.groupby(items):
  tag=dict(zip(items,key if isinstance(key,tuple)else [key]))
  for name in cols:
   val=g[name].values
   assert np.isfinite(val).all()
   records.append(dict(**tag,measure=name,cells=len(val),p05=np.percentile(val,5),p50=np.median(val),p95=np.percentile(val,95),mean=np.mean(val),min=np.min(val),max=np.max(val),over1000=int((val>1000).sum()) if name.endswith('_ms') else np.nan))
 return pd.DataFrame(records)
inputs={}
for k in (data/'clock_inputs').glob('*.npz'):
 m=checks(k);sz,task=k.stem.split('_')
 assert m['code']==sha(src/'sample_clock.py') and m['run']==sha(data/'results'/sz/task/'s62001_p00.npz')
 with np.load(k)as a:
  assert np.all(a['t']==[14,30,60,90,120,150,180,210,240,270,300,330,360])
  assert len(a['frames'])==360
  inputs[k.stem]=(m,dict(zip(a['t'],[[v.tobytes().hex()for v in row] for row in a['wire']])))
assert len(inputs)==6
key=['model','task','n','t'];types=['single','ftc','local']
server=[];cold=[];client=[];hashcheck={};prev={};seals=[]
for title in ['cpu','solo']:
 if title=='solo' and '--initial' in sys.argv:continue
 cert=[];which=list(sorted((data/title).glob('*_*.npz')))
 assert len(which)==14,len(which)
 for k in which:
  m=checks(k);sz,task,n=k.stem.split('_');n=int(n)
  src0=sha(src/('cpu_cost.py'if title=='cpu'else 'isolated.py'))
  assert m['src']==src0 and m['loops']==3
  if m.get('standard'):assert m['standard']==sha(data/'cpu'/k.name)
  dd,refs=inputs[sz+'_'+task]
  assert dd['sha']==m['source']
  with np.load(k)as v:
   a=load(v,'server');sw=load(v,'cold') if title=='cpu' else None
   if title=='cpu'and n==24:
    rt=load(v,'receiver')
    assert len(rt)==13*3*24 and not rt.duplicated(key+['trial','client']).any()
    client.append(rt)
  assert a.model.eq(sz).all()and a.task.eq(task).all()and a.n.eq(n).all()and a.seed.eq(62001).all()and a.panel.eq(0).all()
  assert a['t'].nunique()==(13 if n==24 else 4) and (sw is None or len(sw)==12)
  assert ((a['history']+1)==a.t).all()
  assert np.allclose(a.ftc_ms,a.common_ms+a.ftc_test_ms+a.ftc_pack_ms)
  assert np.allclose(a.single_ms,a.common_ms+a.single_test_ms+a.single_pack_ms)
  assert np.allclose(a.common_ms,a.replay_fit_ms+a.obs_ms+a.recover_ms+a.state_ms)
  if sw is not None:assert np.allclose(sw.switch_path_ms,sw.form_ms+sw.restore_ms+sw.rebuild_ms)
  assert not a.duplicated(key+['trial']).any()
  for it,g in a.groupby('t'):
   hashes=[g['hash_'+name].unique().item()for name in ['single','ftc','lp']]
   if n==24:assert hashes[:2]==refs[it][1:]
   key0=(sz,task,n,it)
   if title=='cpu':hashcheck[key0]=hashes
   else:assert hashcheck[key0]==hashes
  a['mode']=title;server.append(a)
  if sw is not None:sw['mode']=title;cold.append(sw)
  cert.append((m['cpu_model'],m['cpu'],json.dumps(m['libs'],sort_keys=True)))
  seals.append(dict(mode=title,file=k.name,sha=m['sha'],input_sha=m['source'],source_code=m['src'],cpu_model=m['cpu_model'],cpu=m['cpu'],wall_s=m['wall_s'],start=m['start']))
 assert len(set(cert))==1
print('Server cells with matched packet hashes',len(hashcheck))
m=pd.DataFrame(seals).sort_values('start')
assert (m.start.diff().iloc[1:].values/1e9+0.05>=m.wall_s.iloc[:-1].values).all()
assert m.cpu_model.nunique()==m.cpu.nunique()==1
save('machine',m)
server=together(server);cold=together(cold);client=together(client)
save('server_raw',server,True);save('cold_raw',cold,True);save('receiver_raw',client,True)
assert len(client)==5616
server=median(server,key+['mode']);cold=median(cold,key+['mode']);client=median(client,key+['client'])
def paired(x):
 for y in ['single','local']:
  x['extra_'+y+'_ms']=x.ftc_ms-x[y+'_ms']
 return x
server=paired(server);client=paired(client)
server['extra_test_ms']=server.ftc_test_ms-server.single_test_ms
server['peak_MiB']=server.peak_kib/1024
server['min_frame_B']=8432+41*server.n+40+(server.n*10+7)//8
server['fits_total']=server.min_frame_B<=9584
save('server_cells',server)
save('cold_cells',cold)
save('receiver_cells',client)
save('receiver_summary',compress(client.assign(unit=24),['unit'],['original_ms','single_ms','ftc_ms','local_ms','extra_single_ms','extra_local_ms']))
save('receiver_packets',compress(client,['packets'],['original_ms','single_ms','ftc_ms','local_ms','extra_single_ms','extra_local_ms']))
main='cpu'if '--initial' in sys.argv else 'solo'
z=server[server['mode'].eq(main)]
fields=['ftc_ms','single_ms','local_ms','extra_single_ms','extra_local_ms','ftc_test_ms','single_test_ms','extra_test_ms','ftc_pack_ms','single_pack_ms','replay_fit_ms','recover_ms','obs_ms','state_ms','common_ms','peak_MiB']
p24=z[z.n.eq(24)]
sm=compress(p24,['n'],fields);save('server_summary',sm)
save('server_timeline',compress(p24,['t'],fields))
save('server_scale',compress(z[z.task.eq('massive')&z['t'].isin([14,60,180,360])],['n'],fields))
save('server_scale_cells',compress(z[z.task.eq('massive')&z['t'].isin([14,60,180,360])],['n','t'],fields))
save('switch_cold',compress(cold[cold['mode'].eq('cpu')],['n','t'],['form_ms','restore_ms','rebuild_ms','warm_path_ms','switch_path_ms']))
print(m.cpu_model.unique().tolist(),sm.iloc[:8][['measure','cells','p50','p95','over1000']].round(3).to_string(index=False))
if '--sweep' in sys.argv:
 sweep=[];charges=pd.read_csv(out/'capacity_by_request.csv.gz')
 for idx in range(15):
  k=data/'switch'/f'p{idx:02d}.npz';meta=checks(k)
  assert meta['src']==sha(src/'switch.py') and meta['iso']==sha(src/'isolated.py') and meta['engine']==sha(src/'cpu_cost.py')
  assert meta['masks']==sha(data/'masks360.npz') and meta['input']==sha(data/'clock_inputs/q15_massive.npz')
  with np.load(k)as a:g=load(a,'measurements')
  assert g.panel.eq(idx).all()and len(g)==27
  assert (g.t==g.tau+2).all()and (g.load<=128).all()
  for it,x in g.groupby('t'):
   row=charges[(charges.n==24)&(charges.panel==idx)&(charges.payload==128)&(charges.tau==it-2)].iloc[0]
   assert row['tail']==x['tail'].unique().item()and row.prepaid==x['prepaid'].unique().item()
   hashes=[x['hash_'+name].unique().item()for name in ['single','ftc','lp']]
   if idx==0:assert hashes==hashcheck[('q15','massive',24,it)]
  assert (g.cold_ms+g.ftc_ms-g.on_switch_ms).abs().max()<1e-7
  sweep.append(g)
 g=together(sweep);save('switch_sweep_raw',g,True)
 g=median(g,['panel','t','tau'])
 assert len(g)==135
 save('switch_sweep',g)
 a=compress(g,['t'],['form_ms','recover_ms','rebuild_ms','cold_ms','warm_ms','replay_fit_ms','ftc_ms','single_ms','local_ms','on_switch_ms','steady_ms','on_switch_single_ms','steady_single_ms','load','prepaid','tail'])
 save('switch_summary',a)
 print(a[a.measure.eq('on_switch_ms')][['t','p50','p95','over1000']].round(2).to_string(index=False))
