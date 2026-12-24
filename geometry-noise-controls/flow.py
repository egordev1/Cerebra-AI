import torch,math
from torch import nn
from torch.nn import functional as F
def noise(n,rng):
 return .80*F.interpolate(torch.randn(n,3,16,16,generator=rng),scale_factor=4,mode='bilinear',align_corners=False)+.45*F.interpolate(torch.randn(n,3,32,32,generator=rng),scale_factor=2,mode='bilinear',align_corners=False)+.30*torch.randn(n,3,64,64,generator=rng)
class Block(nn.Module):
 def __init__(self,a,b):
  super().__init__();self.c=nn.Conv2d(a,b,3,padding=1);self.n=nn.GroupNorm(4,b);self.d=nn.Conv2d(b,b,3,padding=1);self.m=nn.GroupNorm(4,b)
 def forward(self,x):return F.silu(self.m(self.d(F.silu(self.n(self.c(x))))))
class Flow(nn.Module):
 def __init__(self):
  super().__init__();self.label=nn.Embedding(4,8);self.time=nn.Sequential(nn.Linear(5,16),nn.SiLU(),nn.Linear(16,8));self.a=Block(12+16+2,48);self.b=Block(48,64);self.c=Block(64,96);self.u=Block(96+64,64);self.v=Block(64+48,48);self.out=nn.Conv2d(48,12,3,padding=1);ax=torch.linspace(-1,1,32);yy,xx=torch.meshgrid(ax,ax,indexing='ij');self.register_buffer('pos',torch.stack([xx,yy])[None])
 def forward(self,x,t,y):
  q=t.reshape(-1,1);enc=torch.cat([q,torch.sin(2*math.pi*q),torch.cos(2*math.pi*q),torch.sin(4*math.pi*q),torch.cos(4*math.pi*q)],1);e=torch.cat([self.label(y),self.time(enc)],1)[:,:,None,None].expand(-1,-1,32,32);a=self.a(torch.cat([F.pixel_unshuffle(x,2),e,self.pos.expand(len(x),-1,-1,-1)],1));b=self.b(F.avg_pool2d(a,2));c=self.c(F.avg_pool2d(b,2));u=self.u(torch.cat([F.interpolate(c,scale_factor=2,mode='nearest'),b],1));return F.pixel_shuffle(self.out(self.v(torch.cat([F.interpolate(u,scale_factor=2,mode='nearest'),a],1))),2)
def update(n,opt,x,y,rng):
 z=noise(len(x),rng);t=torch.rand((len(x),),generator=rng);q=t[:,None,None,None];xt=(1-q)*z+q*x;err=n(xt,t,y)-(x-z)
 # Force coherent low-frequency geometry before pixel-level precision.
 loss=err.square().mean()+1.5*F.avg_pool2d(err,2).square().mean()+1.5*F.avg_pool2d(err,4).square().mean()
 assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(n.parameters(),5,error_if_nonfinite=True);opt.step();return float(loss.detach())
@torch.inference_mode()
def sample(n,seeds,labels,steps=40):
 assert not n.training and len(seeds)==len(labels);x=torch.cat([noise(1,torch.Generator().manual_seed(s)) for s in seeds]);y=torch.tensor(labels)
 for i in range(steps):x=x+n(x,torch.full((len(x),),i/steps),y)/steps
 return x.clamp(-1,1)
