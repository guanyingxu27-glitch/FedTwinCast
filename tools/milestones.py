"""Validation-only patience, common target and egress costs at attainment.
A model can stabilize at a poor accuracy. Do not rank models solely by stationarity.
"""
from verify import *
def milestones(raw,xx,tt,out):
 panel=[];stats=[];wdata=[]
 for x,t in itertools.product(xx,tt):
  ck=tickset(360)
  times=np.arange(6,361,6)
  ids=ck.searchsorted(times)
  assert np.array_equal(times,ck[ids])
  home=raw/'analysis';lock=home/'triallock'/x/(t+'.json')
  data={};refs=js(lock);ys={}
  for m in METHODS+['low']:
   q=[];v=[];fees=[]
   k=refs['choice']['fedtwincast' if m=='low' else m]
   for sd in SEEDS:
    f=(home/'lowlift'/x/t/'held'/f'{sd}.npz' if m=='low' else home/'paired'/x/t/'held'/f'{m}_{sd}_{k}.npz')
    b=js(f.with_suffix('.json'))
    assert b['sha']==digest(f) and b['rate_lock' if m=='low' else 'confirm']==digest(lock)
    d=readz(f,['ticks','vy','vpred','valid','cost','roster'])
    assert np.array_equal(d['ticks'],ck)
    assert d['roster']==ys.setdefault(sd,str(d['roster']))
    scorecheck(d['vy'],d['vpred'],d['valid'],SPEC[t][0])
    q.append((d['vpred']==d['vy']).sum(1))
    v.append(d['valid']);fees.append(d['cost'])
   n=np.stack(q).sum(0);v=np.stack(v);f=np.stack(fees)
   windows,entry=stability(ck,v,t)
   assert np.all(f[:,:,4:8].sum(2)==f[:,:,8])
   data[m]=(k,n,f,v,entry,windows)
  s=data['right'][1]
  start=int(s[0])*5;finish=int(s[-5:].sum())
  den=5*6*SPEC[t][2]
  for m,(k,n,f,v,entry,windows)in data.items():
   assert int(n[0])*5==start
   prefix=dict(model=x,task=t,method=m,idx=k)
   j=dict(**prefix,start=100.*start/den,ref=100.*finish/den,
          final=100*n[-1]/(6*SPEC[t][2]),last_window=100.*n[-5:].sum()/den,
          first_stable=next((z['round'] for z in windows if z['passes']),''),
          stable=entry or '',acc_range_pp=windows[-1]['acc_range_pp'],ce_range_pct=windows[-1]['ce_range_pct'])
   stats.append(j)
   hits=np.convolve(n[ids],np.ones(5,dtype='i8'),'valid')
   pts=times[4:]
   for threshold in (50,75,90,95,100):
    good=(hits-start)*100>=(finish-start)*threshold
    if finish<=start:good[:]=False
    passed=np.minimum.accumulate(good[::-1])[::-1]
    upto=int(pts[passed][0]) if passed.any() else None
    row=dict(**prefix,level=threshold,defined=int(finish>start),
      target=(100.*start+(finish-start)*threshold)/den if finish>start else '',
      first=int(pts[good][0]) if good.any() else '',sustained=upto or '',
      left=int(np.sum(good[:-1]&~good[1:])) if finish>start else '')
    for i,name in enumerate(['init','up','down','ack','total']):
     row[name]=float(f[:,upto-1,4+i].mean()) if upto else ''
    panel.append(row)
   for ix,r in enumerate(pts):
    wdata.append(dict(**prefix,round=int(r),hits=int(hits[ix]),n=den,accuracy=100*hits[ix]/den,
                      down=f[:,r-1,6].mean(),total=f[:,r-1,8].mean()))
  print(x,t,'reached 90%',len([a for a in panel if a['model']==x and a['task']==t and a['level']==90 and a['sustained']]),'of',len(data),'unstable',[m for m,d in data.items()if not d[4]])
 for tag,a in [('entry',panel),('plateau',stats),('movavg',wdata)]:emit(out/('quality_'+tag+'.csv'),a)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path)
 p.add_argument('--models',nargs='+',default=MODELS,choices=MODELS)
 p.add_argument('--tasks',nargs='+',default=TASKS,choices=TASKS)
 p.add_argument('--output',type=Path,required=True)
 a=p.parse_args();assert __debug__
 milestones(a.raw,a.models,a.tasks,a.output)
