"""Synthetic-only feasibility of 32x32 K64 code prior. No source, codec, retrieval or real model."""
import torch
from torch import nn
from torch.nn import functional as F
def group(x):
 if x.ndim!=3 or tuple(x.shape[1:])!=(32,32):raise ValueError('grid shape')
 return x.reshape(-1,16,2,16,2).permute(0,1,3,2,4).reshape(-1,256,4)
def ungroup(x):
 if x.ndim!=3 or tuple(x.shape[1:])!=(256,4):raise ValueError('block shape')
 return x.reshape(-1,16,16,2,2).permute(0,1,3,2,4).reshape(-1,32,32)
class Block(nn.Module):
 def __init__(self,w,heads):
  super().__init__();self.h=heads;self.d=w//heads;self.n=nn.LayerNorm(w);self.qkv=nn.Linear(w,3*w);self.p=nn.Linear(w,w);self.n2=nn.LayerNorm(w);self.m=nn.Sequential(nn.Linear(w,4*w),nn.GELU(),nn.Linear(4*w,w))
 def forward(self,x,cache=None,step=False):
  B,T,W=x.shape;q,k,v=self.qkv(self.n(x)).reshape(B,T,3,self.h,self.d).permute(2,0,3,1,4).unbind(0)
  if cache is not None:k=torch.cat([cache[0],k],dim=2);v=torch.cat([cache[1],v],dim=2)
  a=F.scaled_dot_product_attention(q,k,v,is_causal=not step).transpose(1,2).reshape(B,T,W)
  x=x+self.p(a);x=x+self.m(self.n2(x));return x,(k,v)
class Prior(nn.Module):
 def __init__(self,width=96,layers=3,heads=4,classes=1):
  super().__init__()
  if width%heads:raise ValueError('heads')
  self.k=64;self.width=width;self.classes=classes
  self.sub=nn.ModuleList(nn.Embedding(64,width) for _ in range(4));self.pos=nn.Embedding(256,width);self.cls=nn.Embedding(classes,width);self.bos=nn.Parameter(torch.zeros(width))
  self.blocks=nn.ModuleList(Block(width,heads) for _ in range(layers));self.norm=nn.LayerNorm(width)
  self.intra_pos=nn.Embedding(4,width);self.intra_prev=nn.Embedding(64,width);self.cell=nn.GRUCell(width,width);self.head=nn.Linear(width,64)
 def embed_block(self,x):return sum(e(x[...,j]) for j,e in enumerate(self.sub))
 def global_context(self,x,cls):
  # h_j sees class/BOS and completed blocks < j only.
  B,T,_=x.shape
  if T<1 or T>256:raise ValueError('sequence length')
  c=self.cls(cls[:,None]);z=torch.cat([self.bos.expand(B,1,-1),self.embed_block(x[:,:-1])],dim=1)+c+self.pos(torch.arange(T,device=x.device))[None]
  for l in self.blocks:z,_=l(z)
  return self.norm(z)
 def context_step(self,cls,prev,j,cache):
  if j==0:
   if prev is not None or cache is not None:raise ValueError('BOS')
   z=self.bos.expand(len(cls),-1)
  else:
   if prev is None or cache is None:raise ValueError('past required')
   z=self.embed_block(prev)
  z=(z+self.cls(cls)+self.pos.weight[j])[...,None,:];new=[]
  for i,l in enumerate(self.blocks):
   z,kv=l(z,None if cache is None else cache[i],step=True);new.append(kv)
  return self.norm(z[:,0]),new
 def intra(self,h,target):
  # At subcode s the current state sees prior subcodes strictly < s.
  shape=h.shape[:-1];hidden=h.reshape(-1,self.width);t=target.reshape(-1,4);out=[]
  for s in range(4):
   inp=self.intra_pos.weight[s].expand(len(hidden),-1)
   if s>0:inp=inp+self.intra_prev(t[:,s-1])
   hidden=self.cell(inp,hidden);out.append(self.head(hidden))
  return torch.stack(out,dim=1).reshape(*shape,4,self.k)
 def forward(self,x,cls):
  if x.ndim!=3 or x.shape[-1]!=4 or x.dtype!=torch.long:raise ValueError('block inputs')
  return self.intra(self.global_context(x,cls),x)
 @torch.inference_mode()
 def sample(self,cls,seed,blocks=256):
  # Only class and BOS are external inputs; generated codes feed future blocks.
  if not 1<=blocks<=256:raise ValueError('blocks')
  if self.training:raise ValueError('eval only')
  g=torch.Generator(device=cls.device).manual_seed(seed);cache=None;prev=None;out=[]
  for j in range(blocks):
   h,cache=self.context_step(cls,prev,j,cache);codes=[]
   for s in range(4):
    inp=self.intra_pos.weight[s].expand(len(h),-1)
    if s:inp=inp+self.intra_prev(codes[-1])
    h=self.cell(inp,h);token=torch.multinomial(self.head(h).softmax(-1),1,generator=g).squeeze(1);codes.append(token)
   prev=torch.stack(codes,dim=-1);out.append(prev)
  return torch.stack(out,dim=1)
def loss(logits,tokens):
 return F.cross_entropy(logits.reshape(-1,64),tokens.reshape(-1))
