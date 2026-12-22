"""Lumina 10M, entirely randomly initialized decoder-only Transformer."""
import torch
from torch import nn
import torch.nn.functional as F
CONFIG=dict(width=320,layers=7,heads=10,context=512,vocab=2048)
class Block(nn.Module):
    def __init__(self,d,h):
        super().__init__();self.h=h
        self.norm=nn.LayerNorm(d);self.qkv=nn.Linear(d,3*d);self.proj=nn.Linear(d,d)
        self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,4*d),nn.GELU(),nn.Linear(4*d,d))
    def forward(self,x):
        b,t,d=x.shape
        q,k,v=self.qkv(self.norm(x)).view(b,t,3,self.h,d//self.h).permute(2,0,3,1,4)
        y=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x=x+self.proj(y.transpose(1,2).reshape(b,t,d))
        return x+self.ff(x)
class Model(nn.Module):
    def __init__(self,config=CONFIG):
        super().__init__();self.config=dict(config)
        d,l,h,c,v=(config[k] for k in ("width","layers","heads","context","vocab"))
        assert d%h==0
        self.embed=nn.Embedding(v,d);self.pos=nn.Embedding(c,d)
        self.blocks=nn.Sequential(*(Block(d,h) for _ in range(l)),nn.LayerNorm(d))
        self.head=nn.Linear(d,v,bias=False)
    def forward(self,x):
        if x.shape[1]>self.config["context"]:raise ValueError("Context limit")
        return self.head(self.blocks(self.embed(x)+self.pos(torch.arange(x.shape[1],device=x.device))))
