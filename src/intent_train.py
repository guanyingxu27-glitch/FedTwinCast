"""English warm start. Next 120 rounds update only the joint-attention LoRA right factor."""
from last_block import *
def rng_np(seed):return np.random.default_rng(seed+87109)
def take(x):
    if torch.is_tensor(x):return x.detach().cpu().numpy()
    return {k:take(z) for k,z in x.items()}
@torch.no_grad()
def test(d,role,A,B,head):
    idx=np.flatnonzero(d.meta[:,1]==role)
    assert role<3
    out=[]
    for a in range(0,len(idx),128):
        b=d.context(idx[a:a+128]);z=b['x']@A
        logits=d.logits(b,z,B,head)
        out.append(torch.stack([F.cross_entropy(logits,b['y'],reduction='none'),(logits.argmax(1)==b['y']).float()],1))
    return take(torch.cat(out)).astype('f8').mean(0)
def start_model(d,seed):
    rng=rng_np(seed);torch.manual_seed(seed)
    ids=np.flatnonzero(d.meta[:,1]==0)
    A=(torch.randn(H,RANK,device='cuda')/H**.5).requires_grad_()
    B=torch.zeros(RANK,V,device='cuda',requires_grad=True)
    with torch.no_grad():
        acts=[]
        for n in range(0,768,128):
            b=d.context(ids[n:n+128]);acts.append(d.raw(b,A,B))
        x=torch.cat(acts)
    head={'w':torch.zeros(H,int(d.meta[d.meta[:,1]==0,3].max())+1,device='cuda',requires_grad=True),'b':torch.zeros(int(d.meta[d.meta[:,1]==0,3].max())+1,device='cuda',requires_grad=True),
          'mean':x.mean(0),'inv':1./x.std(0).clip(min=.4)}
    opt=torch.optim.AdamW([{'params':[head['w'],head['b']],'lr':.002},
                           {'params':[A],'lr':.0004},{'params':[B],'lr':.0018}],weight_decay=.08)
    objective=[]
    for epoch in range(4):
        order=rng.permutation(ids);sm=[]
        for i in range(0,len(order),64):
            b=d.context(order[i:i+64])
            pred=d.logits(b,b['x']@A,B,head)
            loss=F.cross_entropy(pred,b['y'],label_smoothing=.025)
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_([A,B,head['w'],head['b']],2.)
            opt.step();sm.append(float(loss.detach()))
        objective.append(np.mean(sm))
    print('source losses',np.round(objective,4),'dev before target adaptation',test(d,2,A,B,head),flush=True)
    return dict(A=take(A),B=take(B),**{'head_'+k:v for k,v in take(head).items()},loss=objective)
def adapt(d,seed,source,lr):
    rng=np.random.default_rng(seed+77557)
    A=gpu(source['A']);B=gpu(source['B']).requires_grad_()
    head={k[5:]:gpu(v) for k,v in source.items() if k.startswith('head_')}
    clients=[np.flatnonzero(d.clients==j) for j in range(64)]
    assert sum(map(len,clients))==np.sum(d.meta[:,1]==1)
    for x in clients:assert min(d.meta[x,1])==max(d.meta[x,1])==1
    opt=torch.optim.AdamW([B],lr=lr,weight_decay=.01,eps=1.e-7)
    with torch.no_grad():
        gram=np.zeros((RANK,RANK),'f8');n=0
        for j in range(0,1024,64):
            idx=np.arange(j,j+64)
            assert np.all(d.meta[idx,1]==0)
            e=d.context(idx)
            z=take(e['x']@A).astype('f8')
            z=z[np.arange(32)[None,:]<d.meta[idx,4,None]]
            gram+=z.T@z;n+=len(z)
        G=gram/n
    snapshots=[B.detach().cpu().numpy().copy()];trace=[];losslog=[];summary=[]
    for t in range(1,121):
        active=rng.choice(64,8,replace=False);trace.append(active)
        local=B.detach().repeat(len(active),1,1)
        for step in range(2):
            batch=np.concatenate([rng.choice(clients[u],8,replace=False) for u in active])
            b=d.context(batch)
            local.requires_grad_()
            logits=d.logits(b,b['x']@A,local,head)
            loss=F.cross_entropy(logits,b['y'],reduction='none').view(len(active),-1).mean(1)
            grad,=torch.autograd.grad(loss.sum(),[local])
            denom=torch.linalg.vector_norm(grad,dim=(1,2),keepdim=True).clip(min=1.)
            local=local.detach()-.04*grad/denom
            losslog.append(loss.detach().mean())
        opt.zero_grad(set_to_none=True);B.grad=(B.detach()-local.mean(0))/.08
        torch.nn.utils.clip_grad_norm_([B],.5);opt.step()
        if t%5==0:snapshots.append(B.detach().cpu().numpy().copy())
        if t%30==0:
            summary.append(test(d,2,A,B,head))
            print(t,'development loss & accuracy',np.round(summary[-1],5),flush=True)
    assert np.isfinite(snapshots).all()
    return dict(seed=seed,A=source['A'],B=np.stack(snapshots),G=G,clients=trace,train=take(torch.stack(losslog)),lr=lr,
                stats=np.array(summary),**{k:v for k,v in source.items() if k.startswith('head_')})
