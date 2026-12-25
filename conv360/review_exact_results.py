from review_comm import *
import itertools
ID=['model','task','seed']
def load_set(model,task,sd):
 name=f'{model}_{task}_{sd}'
 src=SD/('verify_inputs_'+name+'.npz')
 dst=SD/('verified_'+name+'.npz')
 a=benchmeta(src.stem);b=benchmeta(dst.stem)
 assert len(a['source'])==15 and a['size']==model and a['seed']==sd and a['task']==task
 assert a['sha']==digest(src.read_bytes())==b['source']
 assert b['sha']==digest(dst.read_bytes())
 for k,f in [('method','review_exact.py'),('impl','review_exact.cc'),('plan','review_plan.json')]:
  assert b[k]==digest((Z/'scripts'/f).read_bytes()),k
 assert a['plan']==b['plan']
 with np.load(src,allow_pickle=False)as x,np.load(dst,allow_pickle=False)as z:
  old=x['truth'];obs=x['received']
  key=z['key'];harms=z['harmed'];first=z['first'];ok=z['accept'];v=z['ablation']
 assert np.array_equal(key,old[:,:4])
 n=len(key);assert n==b['events'] and old.shape==(n,10) and (old[:,4:]<=1).all()
 assert len(np.unique(key,axis=0))==n and harms.shape==first.shape==(n,24) and v.shape==(n,3)
 assert np.all((key[:,0]<15)&(key[:,1]>=14)&(key[:,1]<=24)&(key[:,2]<12)&(key[:,3]>0)&(key[:,3]<1024))
 assert obs.shape==(15,24,24,10) and np.isin(obs,[0,1]).all()
 last=np.max(obs*np.arange(1,11),axis=-1)
 have=np.maximum.accumulate(last,axis=2)>0
 groups=np.where(last,last,have.astype(int)*11)
 members=groups[key[:,0],:,key[:,1]-2]==key[:,2,None]
 assert np.all(members.any(1))
 assert np.array_equal(members,harms!=65535)
 assert np.all(harms[members]<1024) and np.all(v<1024)
 assert (first[members&(harms>0)]<1024).all()and (first[members&(harms>0)]>0).all()
 assert np.array_equal(members&(harms>0),first!=65535)
 bad=(harms>0)&members
 here=np.logical_not(bad.any(1))
 assert np.array_equal(here,ok) and (here!=old[:,4]).sum()==b['reference_mismatch']and (here!=old[:,9]).sum()==b['method_mismatch']
 assert int(members.sum())*1024==b['nmask']
 info=dict(zip(ID,[model,task,sd]))
 inputs=dict(**info,candidates=n,passes=int(here.sum()),member_cases=int(members.sum()),mask_checks=b['nmask'],
  offending_pairs=int(bad.sum()),adverse_mask_checks=int(harms[members].sum()),width=b['width'],denominator=b['denominator'],
  rss_kib=b['maxrss'],seconds=b['seconds'],input_sha=a['sha'],result_sha=b['sha'],engine_sha=b['impl'],code_sha=b['method'],lib_sha=b['lib'])
 choices=dict(zip(['archived','baseline','mean','full','singleton','fedtwincast'],old[:,4:].T))
 choices.update(dict(zip(['zero_predictor','group_centroid','last_bitmap'],(v==0).T)))
 out=[]
 for method,r in choices.items():
  r=r.astype(bool)
  row=dict(**info,method=method,tested=n,correct_pass=int((here&r).sum()),false_pass=int((~here&r).sum()),
           false_reject=int((here&~r).sum()),correct_reject=int((~here&~r).sum()))
  assert sum(row[x] for x in ['correct_pass','false_pass','false_reject','correct_reject'])==n
  out.append(row)
 return inputs,out
def main():
 inputs=[];confusion=[]
 for row in itertools.product(['q15','q30'],['massive','clinc','banking'],range(62001,62007)):
  x,y=load_set(*row);inputs.append(x);confusion.extend(y)
 a=pd.DataFrame(inputs);b=pd.DataFrame(confusion)
 cols=['tested','correct_pass','false_pass','false_reject','correct_reject']
 c=b.groupby('method')[cols].sum()
 c['miss_rate']=100*c.false_pass/(c.false_pass+c.correct_reject)
 c['lost_rate']=100*c.false_reject/(c.correct_pass+c.false_reject)
 assert not a.duplicated(ID).any() and not b.duplicated(ID+['method']).any()
 assert b.groupby(ID).method.nunique().eq(len(c)).all()
 linked=b.merge(a[ID+['candidates','passes']],on=ID,how='left',validate='many_to_one')
 assert linked.tested.eq(linked.candidates).all()
 assert (linked.correct_pass+linked.false_reject).eq(linked.passes).all()
 assert (linked.correct_reject+linked.false_pass).eq(linked.candidates-linked.passes).all()
 assert c.tested.eq(a.candidates.sum()).all()
 print(c.to_string(float_format=lambda x:'%.4f'%x))
 print(a.select_dtypes(include='number').sum().iloc[1:7].astype('int64').to_dict(), 'max bits',int(a.width.max()))
 for name,w in zip(['exact_sources','exact_detail','exact_totals','exact_by_task'],
   [a,b,c.reset_index(),b.groupby(['model','task','method'])[cols].sum().reset_index()]):save(w,name)
if __name__=='__main__':main()
