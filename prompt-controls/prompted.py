import torch,math
from torch import nn
from torch.nn import functional as F
def attrs(a):
 if a.ndim!=2 or a.shape[1]!=2 or not torch.all((a==0)|(a==1)):raise ValueError('roof/annex each 0 or 1')
 return F.one_hot(a.long(),num_classes=2).reshape(len(a),4).float()
class Plan(nn.Module):
 def __init__(self,legal):
  super().__init__();self.register_buffer('legal',torch.as_tensor(legal,dtype=torch.bool));self.lab=nn.Embedding(4,16);self.attr=nn.Linear(4,16,bias=False);self.slot=nn.Embedding(18,16);self.token=nn.Embedding(16,24);self.gru=nn.GRU(72,96,batch_first=True);self.out=nn.Linear(96,15)
 def forward(self,t,y,a):
  prev=F.pad(t[:,:-1],(1,0),value=15);slots=self.slot(torch.arange(18))[None].expand(len(t),-1,-1);lab=torch.cat([self.lab(y),self.attr(attrs(a))],-1)[:,None].expand(-1,18,-1)
  h,_=self.gru(torch.cat((self.token(prev),slots,lab),-1));return self.out(h).masked_fill(~self.legal[None],-1e9)
@torch.inference_mode()
def sample_plan(n,seeds,labels,a):
 assert not n.training and len(seeds)==len(labels)==len(a);out=[]
 for seed,label,aa in zip(seeds,labels,a):
  rng=torch.Generator().manual_seed(seed);y=torch.cat([n.lab(torch.tensor([label])),n.attr(attrs(aa[None]))],1);h=None;prev=torch.tensor([15]);tokens=[]
  for i in range(18):
   slot=n.slot(torch.tensor([i]));z=torch.cat([n.token(prev),slot,y],1)[:,None];z,h=n.gru(z,h);logit=n.out(z[:,0]).masked_fill(~n.legal[i],-1e9);prev=torch.multinomial(logit.softmax(-1),1,generator=rng).flatten();tokens.append(int(prev[0]))
  out.append(tokens)
 return torch.tensor(out,dtype=torch.long)
class Block(nn.Module):
 def __init__(self,w=256):
  super().__init__();self.net=nn.Sequential(nn.LayerNorm(w),nn.Linear(w,w),nn.SiLU(),nn.Linear(w,w))
 def forward(self,x):return x+.35*self.net(x)
class Continuous(nn.Module):
 def __init__(self):
  super().__init__();self.emb=nn.Embedding(4,16);self.attr=nn.Linear(4,16,bias=False);self.plan=nn.Embedding(15,12);self.plancontext=nn.Sequential(nn.Linear(18*12,128),nn.SiLU(),nn.Linear(128,128));self.time=nn.Sequential(nn.Linear(9,32),nn.SiLU(),nn.Linear(32,32));self.input=nn.Linear(180+16+16+128+32,256);self.blocks=nn.Sequential(*[Block() for _ in range(4)]);self.out=nn.Linear(256,180)
 def forward(self,x,t,p,y,a):
  t=t.reshape(-1,1);enc=torch.cat([t]+[g(2*math.pi*f*t) for f in [1,2,4,8] for g in [torch.sin,torch.cos]],1)
  h=self.input(torch.cat([x.flatten(1),self.plancontext(self.plan(p).flatten(1)),self.emb(y),self.attr(attrs(a)),self.time(enc)],1));return self.out(self.blocks(h)).reshape(-1,18,10)
@torch.inference_mode()
def sample_flow(n,seeds,labels,p,a,steps=80):
 assert not n.training and len(seeds)==len(labels)==len(p)==len(a);x=torch.cat([torch.randn(1,18,10,generator=torch.Generator().manual_seed(s)) for s in seeds]);y=torch.tensor(labels)
 for i in range(steps):
  t=torch.full((len(x),),i/steps);q=n(x,t,p,y,a);b=n(x+q/steps,t+1/steps,p,y,a);x=x+(q+b)/2/steps
 return x.clamp(-1,1)
