"""Synthesis Uria: own conditional pixel diffusion, no pretrained weights.

Pilot supports only a small Russian prompt grammar for colored geometric shapes.
The 58M target is a parameter-count configuration, not trained or production quality.
"""
import math
from dataclasses import dataclass,asdict
import torch
from torch import nn
from torch.nn import functional as F

@dataclass(frozen=True)
class Config:
    resolution:int=32
    base:int=24
    cond:int=64
    vocab:int=16
    mults:tuple=(1,2,3,4)
    diffusion_steps:int=1000
PILOT=Config()
TARGET=Config(resolution=64,base=120,cond=320,vocab=2048)

def sinusoid(t,dim):
    half=dim//2
    freqs=torch.exp(-math.log(10000)*torch.arange(half,device=t.device,dtype=torch.float32)/max(half-1,1))
    v=t.to(torch.float32)[:,None]*freqs[None]
    return torch.cat((v.sin(),v.cos()),dim=-1)

class Residual(nn.Module):
    def __init__(self,a,b,cond):
        super().__init__()
        self.norm1=nn.GroupNorm(8,a)
        self.conv1=nn.Conv2d(a,b,3,padding=1)
        self.affine=nn.Linear(cond,2*b)
        self.norm2=nn.GroupNorm(8,b)
        self.conv2=nn.Conv2d(b,b,3,padding=1)
        self.skip=nn.Identity() if a==b else nn.Conv2d(a,b,1)
    def forward(self,x,c):
        h=self.conv1(F.silu(self.norm1(x)))
        scale,bias=self.affine(c).chunk(2,dim=-1)
        h=self.norm2(h)*(1+scale[:,:,None,None])+bias[:,:,None,None]
        return self.skip(x)+self.conv2(F.silu(h))

class Attention(nn.Module):
    def __init__(self,c):
        super().__init__();self.norm=nn.GroupNorm(8,c);self.qkv=nn.Linear(c,3*c);self.proj=nn.Linear(c,c)
        self.heads=4
    def forward(self,x):
        b,c,h,w=x.shape
        seq=self.norm(x).flatten(2).transpose(1,2)
        q,k,v=self.qkv(seq).reshape(b,h*w,3,self.heads,c//self.heads).permute(2,0,3,1,4)
        y=F.scaled_dot_product_attention(q,k,v)
        return x+self.proj(y.transpose(1,2).reshape(b,h*w,c)).transpose(1,2).reshape(b,c,h,w)

class Uria(nn.Module):
    def __init__(self,cfg=PILOT):
        super().__init__();self.cfg=cfg
        ws=[cfg.base*m for m in cfg.mults]
        self.embed=nn.Embedding(cfg.vocab,cfg.cond,padding_idx=0)
        self.time=nn.Sequential(nn.Linear(cfg.cond,2*cfg.cond),nn.SiLU(),nn.Linear(2*cfg.cond,cfg.cond))
        self.text=nn.Sequential(nn.Linear(cfg.cond,2*cfg.cond),nn.SiLU(),nn.Linear(2*cfg.cond,cfg.cond))
        self.input=nn.Conv2d(3,ws[0],3,padding=1)
        self.down=nn.ModuleList();self.downsample=nn.ModuleList()
        prev=ws[0]
        for i,w in enumerate(ws):
            self.down.append(nn.ModuleList((Residual(prev,w,cfg.cond),Residual(w,w,cfg.cond))))
            if i<len(ws)-1:self.downsample.append(nn.Conv2d(w,w,3,stride=2,padding=1))
            prev=w
        self.mid1=Residual(ws[-1],ws[-1],cfg.cond)
        self.attn=Attention(ws[-1])
        self.mid2=Residual(ws[-1],ws[-1],cfg.cond)
        self.up=nn.ModuleList();self.upsample=nn.ModuleList()
        prev=ws[-1]
        for i in range(len(ws)-1,-1,-1):
            w=ws[i]
            self.up.append(nn.ModuleList((Residual(prev+w,w,cfg.cond),Residual(w+w,w,cfg.cond))))
            if i>0:self.upsample.append(nn.Conv2d(w,ws[i-1],3,padding=1));prev=ws[i-1]
        self.out=nn.Sequential(nn.GroupNorm(8,ws[0]),nn.SiLU(),nn.Conv2d(ws[0],3,3,padding=1))
    def forward(self,x,t,tokens):
        if x.ndim!=4 or x.shape[-2:]!=(self.cfg.resolution,self.cfg.resolution):raise ValueError("Wrong image shape")
        if tokens.ndim!=2 or len(tokens)!=len(x):raise ValueError("Invalid text tokens")
        mask=tokens.ne(0).unsqueeze(-1)
        e=(self.embed(tokens)*mask).sum(dim=1)/mask.sum(dim=1).clamp(min=1)
        c=self.time(sinusoid(t,self.cfg.cond))+self.text(e)
        x=self.input(x);skips=[]
        for i,(r1,r2) in enumerate(self.down):
            x=r1(x,c);skips.append(x);x=r2(x,c);skips.append(x)
            if i<len(self.downsample):x=self.downsample[i](x)
        x=self.mid2(self.attn(self.mid1(x,c)),c)
        for i,(r1,r2) in enumerate(self.up):
            x=r1(torch.cat((x,skips.pop()),dim=1),c);x=r2(torch.cat((x,skips.pop()),dim=1),c)
            if i<len(self.upsample):x=self.upsample[i](F.interpolate(x,scale_factor=2,mode="nearest"))
        return self.out(x)

def schedule(cfg,device="cpu"):
    beta=torch.linspace(.0001,.02,cfg.diffusion_steps,device=device)
    return torch.cumprod(1-beta,dim=0)

def noise_loss(model,images,tokens,abar,generator=None):
    t=torch.randint(0,len(abar),(len(images),),device=images.device,generator=generator)
    eps=torch.randn(images.shape,device=images.device,generator=generator)
    a=abar[t,None,None,None]
    noisy=a.sqrt()*images+(1-a).sqrt()*eps
    return F.mse_loss(model(noisy,t,tokens),eps)

@torch.no_grad()
def sample(model,tokens,steps=32,seed=1):
    """Deterministic strided DDIM-style preview from Gaussian noise, no procedural drawing."""
    model.eval();device=next(model.parameters()).device
    g=torch.Generator(device=device).manual_seed(seed)
    cfg=model.cfg;abar=schedule(cfg,device)
    if not 2<=steps<=cfg.diffusion_steps:raise ValueError("Invalid sampling steps")
    ts=torch.linspace(cfg.diffusion_steps-1,0,steps).round().long().tolist()
    x=torch.randn((len(tokens),3,cfg.resolution,cfg.resolution),device=device,generator=g)
    for i,t in enumerate(ts):
        a=abar[t];prev=abar[ts[i+1]] if i+1<len(ts) else x.new_tensor(1)
        pred=model(x,torch.full((len(x),),t,device=device),tokens)
        x0=((x-(1-a).sqrt()*pred)/a.sqrt()).clamp(-1,1)
        # Recompute residual after clipping predicted clean image.
        eps=(x-a.sqrt()*x0)/(1-a).sqrt().clamp(min=1e-8)
        x=prev.sqrt()*x0+(1-prev).sqrt()*eps
    return x.clamp(-1,1)
