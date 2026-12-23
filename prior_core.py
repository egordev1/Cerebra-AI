"""Own conditional causal code-grid prior. No codec or source access in sample()."""
import torch
from torch import nn
from torch.nn import functional as F
K=64;W=96;HEADS=4;LAYERS=3;N=256;BOS=66
class Block(nn.Module):
 def __init__(self):
  super().__init__();self.n1=nn.LayerNorm(W);self.qkv=nn.Linear(W,3*W);self.proj=nn.Linear(W,W);self.n2=nn.LayerNorm(W);self.ff=nn.Sequential(nn.Linear(W,4*W),nn.GELU(),nn.Linear(4*W,W))
 def forward(self,x):
  b,n,_=x.shape;q,k,v=self.qkv(self.n1(x)).reshape(b,n,3,HEADS,W//HEADS).permute(2,0,3,1,4).unbind(0)
  h=F.scaled_dot_product_attention(q,k,v,dropout_p=0.,is_causal=True).transpose(1,2).reshape(b,n,W)
  x=x+self.proj(h);return x+self.ff(self.n2(x))
class Prior(nn.Module):
 def __init__(self):
  super().__init__();self.embed=nn.Embedding(K+3,W);self.pos=nn.Embedding(N+1,W);self.blocks=nn.Sequential(*[Block() for _ in range(LAYERS)]);self.head=nn.Sequential(nn.LayerNorm(W),nn.Linear(W,K))
 def forward(self,seq):
  if seq.ndim!=2 or seq.shape[1]>N+1:raise ValueError('bad sequence')
  return self.head(self.blocks(self.embed(seq)+self.pos(torch.arange(seq.shape[1]))[None]))
def model(seed):
 torch.manual_seed(seed);return Prior()
def teacher(codes,classes):
 if codes.ndim!=2 or codes.shape[1]!=N or classes.shape!=(len(codes),) or codes.dtype!=torch.long or classes.dtype!=torch.long or not ((codes>=0)&(codes<K)).all() or not ((classes>=0)&(classes<2)).all():raise ValueError('invalid grids/classes')
 prefix=torch.stack([classes+K,torch.full_like(classes,BOS)],1)
 return torch.cat([prefix,codes[:,:-1]],1),codes
def batch(n,chairs,lamps):
 g=torch.Generator().manual_seed(8181+n*100003)
 return (tuple(int(x) for x in torch.randint(chairs,(2,),generator=g)),tuple(int(x) for x in torch.randint(lamps,(2,),generator=g)))
@torch.inference_mode()
def sample(m,classes,seeds,steps=N):
 if len(classes)!=len(seeds) or not classes or not 1<=steps<=N or any(x not in (0,1) for x in classes):raise ValueError('sample args')
 m.eval();seq=torch.tensor([[K+x,BOS] for x in classes]);gens=[torch.Generator().manual_seed(s) for s in seeds]
 for _ in range(steps):
  logits=m(seq)[:,-1];probs=logits.softmax(-1);assert torch.isfinite(probs).all()
  nxt=torch.stack([torch.multinomial(probs[i],1,generator=g) for i,g in enumerate(gens)])
  seq=torch.cat([seq,nxt],1)
 return seq[:,2:]
def baselines(train):
 # Laplace alpha .5 on train only, class/position and all-position unigram probabilities.
 one=F.one_hot(train,num_classes=K).double();counts=one.sum(1)+.5;pos=counts/counts.sum(-1,keepdim=True);uni=one.sum((1,2))+.5;uni=uni/uni.sum(-1,keepdim=True)
 return pos,uni
def baseline_nll(pos,codes,cl):
 p=pos[cl][None].expand(len(codes),-1,-1);return -p.gather(-1,codes[...,None]).log().mean()
