"""Reproduce the validation argmax discrepancy of independent batched inference.
Pure numerical diagnostic: same exact server checkpoint, different matrix shapes.
"""
from sbwire import *
if __name__=='__main__':
 if len(sys.argv)==1:arm,sd,t='original',62002,174
 else:
  arm,sd,t=sys.argv[1:];sd=int(sd);t=int(t)
 assert arm in ('original','shared') and 62001<=sd<=62006 and 1<=t<=360
 b=Control(arm,sd)
 U,V=b.U,b.V
 middle=U.new_zeros((32,32))
 for n,(ix,ids,rate) in enumerate(zip(b.active[:t],b.batches[:t],b.ref['rates']),1):
  reps=local(b.view,b.head,ids,b.uc,b.vc,middle.repeat(8,1,1),float(rate),b.pin)
  middle=reps.mean(0)
  assert hasher(take(middle))==b.ref['server'][n-1]
 scalar=middle@V
 batched=middle.repeat(24,1,1)@V
 idx=np.flatnonzero(b.ref['ticks']==t)[0]
 print('server',b.ref['server'][t-1],flush=True)
 print('max_delta_matrix',float((scalar-batched).abs().max()))
 @torch.no_grad()
 def eval_at(W):
  y=[]
  for c in b.val.ctxs:
   x=b.view.logits(b.view.d,c,U,W,b.head,b.pin)
   y.append(x.view(24,-1,x.shape[-1]))
  return take(torch.cat(y,1).flatten(0,1))[b.val.back]
 a=eval_at(scalar);q=eval_at(batched)
 assert np.array_equal(np.argmax(a,1),b.ref['vpred'][idx])
 dry=loadz(b.path(-1,6))
 idx2=np.flatnonzero(dry['ticks']==t)[0]
 assert np.array_equal(np.argmax(q,1),dry['vpred'][idx2])
 diff=np.where(np.argmax(a,1)!=np.argmax(q,1))[0]
 print('max_abs_logit_difference',abs(a-q).max(),'flips',diff)
 for j in diff:
  pos=list(np.argsort(-a[j])[:2])
  print('ambiguous',j,'top_two',pos,'single',a[j,pos],'batched',q[j,pos])
 print('MATCHED_NUMERIC',SZ,TASK,arm,sd,t)
