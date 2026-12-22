"""Qwen2.5 last block with a single rank-32 LoRA on [Q|K|V]. Computes only final-query output."""
from common import *
from pathlib import Path
import struct
MODEL=R.parent/'model'
import torch,torch.nn.functional as F
torch.set_num_threads(2)
DEVICE=os.environ.get('R190_DEVICE','cuda')
def gpu(a,dtype=None):return torch.as_tensor(a,device=DEVICE,dtype=dtype)
def layer_weights():
    # Avoid mapping the entire 1.5B model on a workstation with a small commit margin.
    # The original model file and digest are unchanged. Only read the selected BF16 tensors.
    with (MODEL/'model.safetensors').open('rb') as f:
        h=struct.unpack('<Q',f.read(8))[0]
        assert 0<h<64*1024**2
        entries=json.loads(f.read(h))
        for name,entry in entries.items():
            if not (name.startswith('model.layers.27.') or name=='model.norm.weight'):continue
            a,b=entry['data_offsets']
            assert entry['dtype']=='BF16' and b-a==2*int(np.prod(entry['shape']))
            f.seek(h+8+a)
            raw=bytearray(b-a)
            assert f.readinto(raw)==len(raw)
            weight=torch.frombuffer(raw,dtype=torch.bfloat16).view(entry['shape']).to(DEVICE,torch.float32)
            yield name,weight
def rotate(x):
    return torch.cat([-x[...,64:],x[...,:64]],-1)
def rms(x,w):
    return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1.e-6)*w
class Last:
    def __init__(self,portion=.16):
        if DEVICE=='cuda':torch.cuda.set_per_process_memory_fraction(portion)
        z=load(O/'intent.npz')
        self.meta=z['meta'];self.clients=z['client']
        self.h=np.load(O/'intent_pre.npy',mmap_mode='r')
        assert len(self.h)==len(self.meta)
        self.bin={}
        for name,weight in layer_weights():
            if name=='model.norm.weight':self.last=weight
            else:self.bin[name[16:]]=weight
        assert len(self.bin)==12 and len(self.last)==H
        for m in ['weight','bias']:
            self.bin['qkv.'+m]=torch.cat([self.bin['self_attn.'+x+'_proj.'+m] for x in ['q','k','v']],0)
        a=torch.arange(32,device=DEVICE,dtype=torch.float32)[:,None]/(1.e6**(torch.arange(64,device=DEVICE)/64.))
        self.cos=torch.cat([a.cos(),a.cos()],1);self.sin=torch.cat([a.sin(),a.sin()],1)
    def context(self,ind):
        h=gpu(np.array(self.h[ind]),torch.float32)
        n=len(ind);row=torch.arange(n,device=DEVICE);pos=gpu(self.meta[ind,4]-1,torch.int64)
        x=rms(h,self.bin['input_layernorm.weight'])
        base=F.linear(x,self.bin['qkv.weight'],self.bin['qkv.bias'])
        return dict(x=x,q=base[row,pos,:H],kv=base[:,:,H:],res=h[row,pos],pos=pos,y=gpu(self.meta[ind,3],torch.int64))
    def forward(self,b,z,B,init=False):
        # Each batch sorted into equal-size groups. Each group uses its own B.
        # Q and K,V completely share the left low-rank projection.
        n=len(z);w=self.bin;pos=b['pos'];ix=torch.arange(n,device=DEVICE)
        if B.ndim==2:B=B[None]
        g=len(B);assert n%g==0
        q=b['q']+torch.bmm(z[ix,pos].view(g,-1,RANK),B[:,:,:H]).reshape(n,H)
        kv=b['kv']+torch.bmm(z.reshape(g,-1,RANK),B[:,:,H:]).reshape(n,32,512)
        q=q.view(n,2,6,128)
        k,v=[x.transpose(1,2) for x in kv.reshape(n,32,2,2,128).unbind(2)]
        q=q*self.cos[pos,None,None,:]+rotate(q)*self.sin[pos,None,None,:]
        k=k*self.cos[None,None]+rotate(k)*self.sin[None,None]
        a=(q@k.transpose(-1,-2))*(128.**-.5)
        a=a.masked_fill(torch.arange(32,device=DEVICE)[None,None,None,:]>pos[:,None,None,None],-torch.inf)
        y=(a.softmax(-1)@v).reshape(n,H)
        y=b['res']+F.linear(y,w['self_attn.o_proj.weight'])
        x=rms(y,w['post_attention_layernorm.weight'])
        out=F.silu(F.linear(x,w['mlp.gate_proj.weight']))*F.linear(x,w['mlp.up_proj.weight'])
        return rms(y+F.linear(out,w['mlp.down_proj.weight']),self.last)
    def raw(self,b,A,B):
        return self.forward(b,b['x']@A,B)
    def logits(self,b,z,B,head):
        o=self.forward(b,z,B)
        return (o-head['mean'])*head['inv']@head['w']+head['b']
@torch.inference_mode()
def validate():
    from transformers import Qwen2Config
    from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer,Qwen2RotaryEmbedding
    cfg=Qwen2Config.from_pretrained(MODEL,local_files_only=True)
    cfg._attn_implementation='eager'
    net=Last();torch.manual_seed(819)
    native=Qwen2DecoderLayer(cfg,27).eval()
    native.load_state_dict({k:v.cpu() for k,v in net.bin.items() if not k.startswith('qkv.')})
    native=native.cuda()
    ro=Qwen2RotaryEmbedding(cfg).cuda()
    ids=np.arange(32)*79
    b=net.context(ids)
    truth=[];adapt=[]
    h=gpu(np.array(net.h[ids]),torch.float32)
    angles=ro(h,torch.arange(32,device='cuda')[None])
    floor=torch.full((32,32),-torch.inf,device='cuda').triu(1)[None,None]
    for a in (0.,.004):
        A=torch.randn((H,RANK),device='cuda')*.025;B=torch.randn((RANK,V),device='cuda')*a
        adapters=[]
        for name,start,end in [('q',0,H),('k',H,H+256),('v',H+256,V)]:
            head=getattr(native.self_attn,name+'_proj')
            def add(x,args,out,d=B[:,start:end]):return out+(args[0]@A)@d
            adapters.append(head.register_forward_hook(add))
        ref=native(h,position_embeddings=angles,attention_mask=floor)
        for hook in adapters:hook.remove()
        f=rms(ref[torch.arange(len(h)),b['pos']],net.last)
        ans=net.raw(b,A,B)
        rel=float((f-ans).norm()/f.norm());assert rel<5.e-5,rel
        print('match',a,rel,'abs',float((f-ans).abs().max()),flush=True)
        truth.append(rel)
    write_stats(O/'last_check.json',dict(relative=truth,torch=str(torch.__version__)))
if __name__=='__main__':validate()

