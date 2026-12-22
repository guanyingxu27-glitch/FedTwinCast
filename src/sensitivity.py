"""Source-only local output sensitivity of each right-factor column and per-block row Gram.
No evaluation identities, network data or newer versions used.
"""

from last_block import *
G=8;D0=V//G
def save_grams(task,seed,weights,G0,order,count):
    assert weights.shape==(V,) and np.isfinite(weights).all() and weights.min()>=0
    assert G0.shape==(G,RANK,RANK)
    G0=(G0+G0.transpose(0,2,1))*.5
    assert np.isfinite(G0).all() and min(np.linalg.eigvalsh(G0).flat)>-1.e-6
    path=O/f'sens_{task}_{seed}.npz'
    pathsave(path,col=weights,rowgram=G0,order=order,count=count)
    print(task,seed,'shares',np.round(np.trace(G0,axis1=1,axis2=2)/np.trace(G0.sum(0)),3),flush=True)
def attention(d,z,seed,N=1536,draws=3):
    torch.manual_seed(190013)
    w=gpu(z['B'][0]);A=gpu(z['A'])
    head={k[5:]:gpu(x) for k,x in z.items() if k.startswith('head_')}
    acc=torch.zeros((G,RANK,RANK),dtype=torch.float64,device='cuda')
    col=torch.zeros(V,dtype=torch.float64,device='cuda')
    src=np.flatnonzero(d.meta[:,1]==0)[:N]
    for i in range(0,N,64):
        b=d.context(src[i:i+64])
        y=b['x']@A
        B=w.repeat(len(y),1,1).requires_grad_()
        logits=d.logits(b,y,B,head)
        p=logits.detach().softmax(1)
        for k in range(draws):
            # E[gg^T|x] = diag(p) - p p^T; unbiased MC estimator without target labels.
            vec=p.sqrt()*(2*torch.randint(0,2,p.shape,device='cuda')-1)
            vec-=p*vec.sum(1,keepdim=True)
            grad,=torch.autograd.grad((logits*vec).sum(),[B],retain_graph=k<draws-1)
            col+=grad.square().sum((0,1)).double()
            u=grad.reshape(len(grad),RANK,G,-1).permute(2,1,0,3).reshape(G,RANK,-1)
            acc+=(u@u.transpose(1,2)).double()
    save_grams('intent',seed,col.cpu().numpy()/(N*draws),acc.cpu().numpy()/(N*draws),np.arange(V),N)
