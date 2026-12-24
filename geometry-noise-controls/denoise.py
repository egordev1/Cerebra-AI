import torch
from torch import nn
from torch.nn import functional as F
def blur(x):return F.avg_pool2d(F.pad(x,(1,1,1,1),'reflect'),3,1)
def baseline(x):
 y=x.mean(1,keepdim=True);c=x-y
 return (.70*y+.30*blur(y)+blur(c)).clamp(0,1)
def corrupt(x,g):
 n=len(x);ch=torch.rand(n,1,1,1,generator=g)*.10+.06;lu=torch.rand(n,1,1,1,generator=g)*.065+.015
 z=torch.randn(x.shape,generator=g);z=z-z.mean(1,keepdim=True)
 a=torch.randn(n,1,64,64,generator=g);return (x+ch*z+lu*a).clamp(0,1)
class Denoise(nn.Module):
 def __init__(self):
  super().__init__();self.first=nn.Conv2d(3,24,3,padding=1,padding_mode='reflect');self.body=nn.Sequential(nn.SiLU(),nn.Conv2d(24,32,3,padding=1,padding_mode='reflect'),nn.SiLU(),nn.Conv2d(32,32,3,padding=1,padding_mode='reflect'),nn.SiLU(),nn.Conv2d(32,24,3,padding=1,padding_mode='reflect'),nn.SiLU(),nn.Conv2d(24,3,3,padding=1,padding_mode='reflect'))
 def forward(self,x):
  if x.ndim!=4 or x.shape[1:]!=(3,64,64):raise ValueError('only RGB64')
  return x-.35*self.body(self.first(x)).tanh()
def grad(x):return x[:,:,:,1:]-x[:,:,:,:-1],x[:,:,1:,:]-x[:,:,:-1,:]
def update(n,opt,x,g):
 inp=corrupt(x,g);y=n(inp);dx,dy=grad(y);tx,ty=grad(x);loss=F.l1_loss(y,x)+.5*(F.l1_loss(dx,tx)+F.l1_loss(dy,ty))
 assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();opt.step();return loss.item()
