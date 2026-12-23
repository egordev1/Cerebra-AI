import torch
from torch import nn
from torch.nn import functional as F
class UriaResidualAE(nn.Module):
 def __init__(self):
  super().__init__();self.detail=nn.Sequential(nn.Conv2d(3,48,3,padding=1),nn.SiLU(),nn.Conv2d(48,48,3,padding=1),nn.SiLU(),nn.Conv2d(48,48,3,padding=1),nn.SiLU(),nn.Conv2d(48,12,3,padding=1),nn.PixelShuffle(2));nn.init.zeros_(self.detail[-2].weight);nn.init.zeros_(self.detail[-2].bias)
 def encode(self,x):return F.pixel_unshuffle(F.interpolate(x,size=(64,64),mode='bilinear',align_corners=False,antialias=True),2)
 def decode(self,z):
  lo=F.pixel_shuffle(z,2);return (F.interpolate(lo,size=(128,128),mode='bilinear',align_corners=False)+self.detail(lo)).clamp(0,1)
 def forward(self,x):
  z=self.encode(x);return self.decode(z),z
