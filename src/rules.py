"""Per-group packet selection with an independent mask reference and explicit unknown state."""
from reference import *
def compare_grid(plan,p,pair):
 # For the first varying record of each group and a zero-input record if available,
 # validate against the complete legal byte grid on the projected MSE, retaining ties.
 lab,groups,mix=qd.labels_of(p)
 L,D=pair;ms=plan.m[plan.g,plan.i]
 checked=0;gap=0.;ties=0;zeros=0
 for k,r in enumerate(lab):
  ix=np.flatnonzero(mix[k]);u=mix[k,ix]
  changed=(L[k]!=plan.lam[r,plan.g,plan.i])|(D[k]!=plan.delta[r,plan.g,plan.i])
  z=np.all(p.x[ix]==0.,axis=(0,2))
  ids=[]
  if np.any(changed):ids.append(int(changed.argmax()))
  if np.any(z):ids.append(int(z.argmax()))
  for j in set(ids):
   x=p.x[ix,j];a=ms[j];y=p.center[j]
   A=a@a;B=u@(x@a);C=u@np.sum(x*x,axis=1);E=y@a;F=u@(x@y)
   g=np.arange(256)[:,None]/127
   v=(1-np.arange(256)/255)[None] if r else np.ones((1,1))
   vals=(y@y)+A*g*g+C*v*v+2*(B*g*v-E*g-F*v)
   val=float(vals[round(127*L[k,j]),round(255*D[k,j])])
   diff=val-vals.min()
   assert diff<=2e-11*max(1.,float(y@y)),(diff,r,j)
   gap=max(gap,float(diff));checked+=1
   ties+=int(np.count_nonzero(vals==vals.min())>1);zeros+=int(z[j])
 return checked,gap,ties,zeros
def code_values(raw,lab,pair):
 arr=lambda x,y:np.stack([np.rint(127*x),np.rint(255*y)],axis=-1).astype('i4')
 return arr(raw.l[lab],raw.d[lab]),arr(*pair)
def admitted(step,base,delta):
 # All admissible positive positions on the quantized ray are k/gcd.
 delta=delta[step];base=base[step]
 nonzero=delta!=0
 if not nonzero.any():return []
 d=delta[nonzero];o=base[nonzero]
 divisor=np.gcd.reduce(abs(d));z=d//divisor
 room=np.where(z<0,o,255-o)
 cap=int(np.min(room//abs(z)))
 return np.arange(1,cap+1,dtype='f8')/int(divisor)
def action_deck(raw,org,edit):
 mask=(org!=edit).any(-1)
 packets=np.unique(raw.pos[mask])
 u=int(np.sum(PH[packets]))
 codes=np.array([0]+sorted(set([int(PH[x]) for x in packets]+[int(PH[a]+PH[b]) for a,b in itertools.combinations(packets,2)]+[u])-{0}))
 return u,codes
def control_values(G,nums):
 benefit=nums@G.utility()/sum(nums)
 single=G.a+np.diagonal(G.b+G.c,axis1=1,axis2=2)
 ok1=~(ALL[:,(single<0).any(0)].any(1))
 full=((G.a+G.b.sum(-1))@ALL.T)+np.sum((ALL@G.c)*ALL,axis=2)
 ok2=(full>=0).all(0)
 return benefit,np.column_stack((IDS==0,benefit>=0,ok2,ok1))
def compare_signed(G,k,idx,z):
 return G.gain(ALL[idx],ALL[k])[z]
def get_candidates(G,eligible,order,check):
 n=0;skip=np.zeros(1024,bool)
 for sel in order:
  if skip[sel]:continue
  n+=1
  ok,z,m=check(int(sel),G)
  if ok>0:return int(sel),n,False
  if ok<0:return 0,n,True
  assert m>0 and (sel&m)>0
  # A certificate of harm depends only on the subset received.
  skip|=(IDS&m)==(sel&m)
 raise RuntimeError('Empty candidate must be feasible')
def update_gains(plan,labels,pair,codes):
 L=plan.lam.copy();D=plan.delta.copy()
 ix=(labels[:,None],plan.g,plan.i)
 take=ALL[np.asarray(codes,dtype=int)][:,plan.start-1].astype(bool)
 L[ix]=np.where(take,pair[0],L[ix]);D[ix]=np.where(take,pair[1],D[ix])
 return replace(plan,lam=L,delta=D)
def max_mask(G,sel):
 val,idx,code=one_test(G,sel)
 return (min(0.,val),idx,code) if val<0 else (0.,idx,0)
def direct_parts(G,code):
 x=ALL*ALL[code]
 # Independent full packet-space dot products, common mask in both branches.
 cc=-np.einsum('nmp,mp->nm',x@G.c,x)
 rc=(G.a@x.T)+np.einsum('nmp,mp->nm',ALL@G.b.swapaxes(1,2),x)
 return rc,cc
def ray_test(rc,cc,weights,alphas):
 ans=np.zeros(7,'i8')
 if not len(alphas):return ans
 pos=cc>0.
 if not pos.any():
  ans[4]=1
  return ans
 low=np.min(rc[pos]/cc[pos]);up=(weights@rc.sum(1))/(weights@cc.sum(1))
 for alpha in alphas:
  ans[0]+=1
  value=alpha*(rc-alpha*cc)
  a=bool(weights@value.sum(1)>0 and value.min()<0)
  g=bool(low<alpha<up)
  at=bool(alpha==low or alpha==up)
  ans[1]+=a;ans[2]+=g;ans[3]+=int(g!=a);ans[5]+=at
  if abs(alpha-low)<=1.e-12 or abs(alpha-up)<=1.e-12:ans[6]+=1
 return ans
class Decision:
 def __init__(self,plan,raw,replay,C,w,sref,params,records=True,prunecheck=False):
  p,inv,ix=replay
  labels,self.k,mat=qd.labels_of(p)
  self.labels=labels;self.inv=inv
  self.pair=pair=qd.propose(plan,p)
  self.count=(mat>0)@p.weight
  self.g=G=qd.contributions(plan,p,w,pair)
  self.ix=ix
  self.codes=[];self.scores=[];self.hist=[];self.events=[];self.rays=np.zeros(7,'i8')
  self.metrics=collections.Counter();self.records=records
  self.stat=dict(max_projection=0.,max_coef=0.,max_mask=0.,max_conditional=0.,max_fit=0.,max_witness=0.,max_cert_ratio=0.,max_envelope=0.,max_score=0.)
  self.setup=(raw,C,w,sref,params)
  self.p=p
  self.orig,self.edit=code_values(raw,labels,pair)
  if records:
   start=time.perf_counter()
   fields=self.setup
   ref,forward,support,cert=dense_coeff(raw,sref,C,w,ix,p.label,pair[0],pair[1],self.k,p)
   self.ref=ref;self.certs=cert;self.support=support
   self.stat['max_projection']=float(np.max(abs(forward-p.x)))
   self.stat['max_coef']=float(max(np.max(abs(a-b)) for a,b in zip((G.a,G.b,G.c),(ref.a,ref.b,ref.c))))
   assert self.stat['max_projection']<2.e-9 and self.stat['max_coef']<2.e-8
   pr=replace(p,x=forward,e=p.center-forward)
   direct_pair=qd.propose(plan,pr)
   direct_codes=code_values(raw,labels,direct_pair)[1]
   self.metrics['direct_fit_differences']=int((self.edit!=direct_codes).sum())
   unique=qd.propose(plan,replace(p,weight=np.ones_like(p.weight)))
   self.metrics['freq_code_differences']=int((self.edit!=code_values(raw,labels,unique)[1]).sum())
   self.metrics['fit_fields']=int(self.edit.size)
   z,err,ties,zeros=compare_grid(plan,p,pair)
   self.metrics['exhaustive_records']=z;self.metrics['zero_records']=zeros
   self.metrics['grid_ties']=ties;self.stat['max_fit']=err
   self.metrics['reference_s']=time.perf_counter()-start
  else:
   raise ValueError('reference required in this build')
  self.seen={}
  for k,r in enumerate(labels):
   self.group(k,r,bool(prunecheck))
  self.codes=np.array(self.codes,'i4').T
  self.scores=np.array(self.scores).T
  self.hyp=np.array(self.hist,'i4')
  self.metrics['groups']=len(labels)
  self.metrics['distinct_histories']=len(ix)
  self.metrics['client_versions']=len(inv)
 def group(self,k,r,prunecheck):
  ids=np.flatnonzero(self.k==k)
  G=self.g.rows(ids);F=self.ref.rows(ids)
  multiplicity=self.p.weight[ids]
  ixs=self.ix[ids]
  raw,C,w,forecast,params=self.setup
  L,D=self.pair
  envelope=self.certs[ids];effect=self.support[ids]
  self.stat['max_envelope']=max(self.stat['max_envelope'],float(max(envelope)))
  active,deck=action_deck(raw,self.orig[k],self.edit[k])
  scores,conds=control_values(G,multiplicity)
  legal=IDS[(IDS&active)==IDS]
  order=legal[np.argsort(-scores[legal],kind='stable')]
  score_ref=F.utility()
  self.stat['max_score']=max(self.stat['max_score'],float(abs(scores-multiplicity@score_ref/sum(multiplicity)).max()))
  picks=[int(order[conds[order,j]][0]) for j in range(4)]
  def resolve(i,m,sel,refval):
   if not (effect[i]&ALL[m&sel].astype(bool)).any():return 1
   if refval>envelope[i]:return 1
   if refval< -envelope[i]:return 0
   key=(k,i,m,m&sel)
   if key in self.seen:return self.seen[key]
   self.metrics['refined_pairs']+=1
   for precision in [53,128,256]:
    lo,hi=narrowed(raw,forecast[ixs[i]],C,w,ids[i],L[k],D[k],int(r),m,sel,precision)
    if lo>=0 or hi<0:
     self.metrics['interval_'+str(precision)]+=1
     self.seen[key]=int(lo>=0);return self.seen[key]
   self.metrics['ambiguous_pairs']+=1;self.seen[key]=-1
   return -1
  def screen(sel,cur):
   if sel==0:return 1,0,0
   v,i,m=one_test(cur,sel)
   if v< -envelope[i]:return 0,i,m
   if v>=max(envelope):return 1,i,m
   # A zero correction on a receiver is an identity branch, not an
   # allowance to accept small positive changes.
   for j in range(len(ids)):
    code=int((effect[j]@PH))&sel
    if not code:continue
    vv,_,mm=one_test(cur.rows([j]),code)
    if vv< -envelope[j]:return 0,j,mm
    if vv>=envelope[j]:continue
    x=mincost(cur.rows([j]),sel)[0]
    flags=np.flatnonzero(((IDS&code)!=0)&(x<=envelope[j]))
    for m1 in flags[np.argsort(x[flags])]:
     ok=resolve(j,int(m1),sel,float(x[m1]))
     if ok!=1:return ok,j,int(m1)
   return 1,0,0
  chosen,trials,unresolved=get_candidates(G,active,order,screen)
  self.metrics['screenings']+=trials
  self.metrics['unresolved_selected_groups']+=unresolved
  picks.append(chosen)
  if prunecheck:
   self.metrics['unpruned_groups']+=1
   for ct,s in enumerate(order,1):
    ok=screen(int(s),G)[0]
    if ok!=0:
     self.metrics['unpruned_screenings']+=ct
     assert (int(s) if ok>0 else 0)==chosen
     break
  self.codes.append(picks)
  points=scores[picks]
  assert np.min(points)>-1e-12
  self.scores.append(points*multiplicity.sum())
  self.metrics['active_codes']+=len(legal)
  self.metrics['nonempty_selected']+=int(chosen!=0)
  self.metrics['distinct_group_histories']+=len(ids)
  self.hist.append([int(r),int(sum(multiplicity)),int(active),*picks])
  if not self.records:return
  # Every ray is compared under the same packet codes; add selected sets for wire checks.
  for sel in sorted(set(map(int,deck))|set(picks)):
   if sel==0:continue
   rc,cc=direct_parts(F,sel)
   full=rc-cc
   minid=np.unravel_index(full.argmin(),full.shape)
   j,m=map(int,minid)
   v,wi,wm=max_mask(G,sel)
   diff=abs(v-float(full[j,m]))
   self.stat['max_conditional']=max(self.stat['max_conditional'],diff)
   self.stat['max_witness']=max(self.stat['max_witness'],abs(float(full[wi,wm])-v))
   quick=mincost(G,sel)
   evaldiff=abs(quick-full)
   self.stat['max_mask']=max(self.stat['max_mask'],float(evaldiff.max()))
   ratio=np.max(evaldiff/np.maximum(1e-290,envelope[:,None]))
   self.stat['max_cert_ratio']=max(self.stat['max_cert_ratio'],float(ratio))
   if ratio>1.:raise ArithmeticError(('unbounded comparison',ratio))
   self.metrics['mask_pairs']+=len(ids)*1024
   self.metrics['mask_pairs_expanded']+=int(multiplicity.sum())*1024
   if diff>1.e-8:raise ArithmeticError(('conditional',diff))
   ok=screen(sel,G)[0]
   if full.min()<-max(envelope):truth=0
   else:
    truth=1
    for row in range(len(ids)):
     support=int(effect[row]@PH)&sel
     if not support:continue
     checks=np.flatnonzero(((IDS&support)!=0)&(full[row]<=envelope[row]))
     for m0 in checks:
      o=resolve(row,int(m0),sel,float(full[row,m0]))
      if o==0:truth=0;break
      if o<0:truth=-1
     if truth==0:break
   if sel==chosen and (ok!=1 or truth!=1):raise ArithmeticError(('unsafe selected',k,sel,truth,ok))
   if sel not in deck:continue
   self.metrics['matched_candidates']+=1
   d=self.edit[k]-self.orig[k]
   keep=ALL[sel,raw.pos].astype(bool)
   ray=admitted(keep,self.orig[k],d)
   self.rays+=ray_test(rc,cc,multiplicity,ray)
   votes=[int(z) for z in conds[sel]]+[int(ok)]
   self.metrics['legacy_tol_false']+=int(truth==0 and v>= -2.e-12*max(1.,float((abs(G.a).sum(-1)+abs(G.b).sum((1,2))+abs(G.c).sum((1,2))).max())))
   self.events.append((int(r),int(sel),int(truth),*votes,int(ixs[j]),int(m),-float(full[j,m]),float(scores[sel]),float(v),float(full[:,1023].min()),len(ray),int(full[:,1<<np.arange(10)].min()>=0)))
import collections
