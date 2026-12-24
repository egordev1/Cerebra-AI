"""Synthesis Uria Origin, leaf global-latent research diagnostic (not a release)."""
import torch
from torch import nn
import torch.nn.functional as F
class Res(nn.Module):
 def __init__(self,c):
  super().__init__();self.a=nn.Conv2d(c,c,3,padding=1);self.b=nn.Conv2d(c,c,3,padding=1);self.n1=nn.GroupNorm(8,c);self.n2=nn.GroupNorm(8,c)
 def forward(self,x):return F.silu(x+self.n2(self.b(F.silu(self.n1(self.a(x))))))
class LeafDecoder(nn.Module):
 def __init__(self):
  super().__init__();self.fc=nn.Linear(64,96*4*4);self.d0=Res(96);self.d1=nn.Sequential(nn.Conv2d(96,64,3,padding=1),Res(64));self.d2=nn.Sequential(nn.Conv2d(64,40,3,padding=1),Res(40));self.d3=nn.Sequential(nn.Conv2d(40,24,3,padding=1),Res(24));self.out=nn.Conv2d(24,3,3,padding=1)
 def forward(self,z):
  x=self.d0(self.fc(z).reshape(-1,96,4,4));x=self.d1(F.interpolate(x,scale_factor=2,mode='nearest'));x=self.d2(F.interpolate(x,scale_factor=2,mode='nearest'));x=self.d3(F.interpolate(x,scale_factor=2,mode='nearest'));return torch.sigmoid(self.out(x))
@torch.no_grad()
def sample(model,seeds):
 z=torch.stack([torch.randn(64,generator=torch.Generator().manual_seed(int(s))) for s in seeds]);return model(z)
