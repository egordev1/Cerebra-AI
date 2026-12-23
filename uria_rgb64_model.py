"""Own RGB64 x0-prediction diffusion model used for two-photo sanity experiment."""
import torch
from torch import nn
from uria_latent_model import LatentUria,tokenize,schedule
class RGB64Uria(LatentUria):
 def __init__(self):
  super().__init__();self.inp=nn.Conv2d(3,48,3,padding=1);self.out[-1]=nn.Conv2d(48,3,3,padding=1)
 def forward(self,x,t,ids):return torch.tanh(super().forward(x,t,ids))
