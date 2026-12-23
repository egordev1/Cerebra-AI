"""Own compact VQ codec; only a stage1 known-input reconstruction test."""
import torch,math
from torch import nn
from torch.nn import functional as F
K=64;D=16;BITS=16*16*6
def nearest(z,e):
 flat=z.permute(0,2,3,1).reshape(-1,z.shape[1])
 dist=flat.square().sum(1,keepdim=True)+e.square().sum(1)[None]-2*flat@e.T
 return dist.argmin(1).reshape(z.shape[0],z.shape[2],z.shape[3])
def kmeans(points,k=64,seed=71,iterations=25):
 if len(points)<k:raise ValueError('insufficient vectors')
 g=torch.Generator().manual_seed(seed)
 centers=points[torch.randperm(len(points),generator=g)[:k]].clone()
 for _ in range(iterations):
  ids=(points.square().sum(1,keepdim=True)+centers.square().sum(1)[None]-2*points@centers.T).argmin(1)
  sums=torch.zeros_like(centers).index_add_(0,ids,points);counts=torch.bincount(ids,minlength=k)
  centers=torch.where(counts[:,None]>0,sums/counts.clamp_min(1)[:,None],centers)
 return centers
class Codec(nn.Module):
 def __init__(self):
  super().__init__()
  self.encoder=nn.Sequential(nn.Conv2d(3,32,4,2,1),nn.GroupNorm(4,32),nn.SiLU(),nn.Conv2d(32,48,4,2,1),nn.GroupNorm(4,48),nn.SiLU(),nn.Conv2d(48,48,3,padding=1),nn.GroupNorm(4,48),nn.SiLU(),nn.Conv2d(48,D,1))
  self.codebook=nn.Embedding(K,D);nn.init.uniform_(self.codebook.weight,-.25,.25)
  self.decoder=nn.Sequential(nn.Conv2d(D,48,3,padding=1),nn.GroupNorm(4,48),nn.SiLU(),nn.Conv2d(48,48,3,padding=1),nn.GroupNorm(4,48),nn.SiLU(),nn.Upsample(scale_factor=2,mode='bilinear',align_corners=False),nn.Conv2d(48,32,3,padding=1),nn.GroupNorm(4,32),nn.SiLU(),nn.Upsample(scale_factor=2,mode='bilinear',align_corners=False),nn.Conv2d(32,3,3,padding=1),nn.Sigmoid())
 def vectors(self,ids):return self.codebook(ids).permute(0,3,1,2).contiguous()
 def decode_indices(self,ids):return self.decoder(self.vectors(ids))
 def forward(self,x):
  z=self.encoder(x);ids=nearest(z,self.codebook.weight);q=self.vectors(ids)
  st=q.detach()+(z-z.detach())
  return dict(pred=self.decoder(st),ids=ids,z=z,q=q)
@torch.no_grad()
def init_codebook(m,train):
 z=torch.cat([m.encoder(x) for x in train.split(4)]);m.codebook.weight.copy_(kmeans(z.permute(0,2,3,1).reshape(-1,D),seed=71))
def model(seed):
 torch.manual_seed(seed);return Codec()
def objective(o,x):
 return F.l1_loss(o['pred'],x)+F.mse_loss(o['q'],o['z'].detach())+.25*F.mse_loss(o['z'],o['q'].detach())
def palette(train):
 x=F.avg_pool2d(train,4).permute(0,2,3,1).reshape(-1,3)
 return kmeans(x,seed=73)
def palette_reconstruct(x,pal):
 ids=nearest(F.avg_pool2d(x,4),pal);q=pal[ids].permute(0,3,1,2)
 return ids,F.interpolate(q,size=(64,64),mode='bilinear',align_corners=False)
def occupancy(ids):
 counts=torch.bincount(ids.reshape(-1),minlength=K);prob=counts.double()/counts.sum();p=prob[prob>0];h=float(-(p*p.log()).sum())
 return dict(active=int((counts>0).sum()),largest_fraction=float(prob.max()),entropy_nats=h,perplexity=math.exp(h))
def grid_diagnostic(ids):
 o=occupancy(ids);o.update(grids=len(ids),unique_grids=int(torch.unique(ids.flatten(1),dim=0).shape[0]));return o
def occupancy_pass(o):return o['active']>=32 and o['largest_fraction']<=.40
def batch(n,chairs,lamps):
 g=torch.Generator().manual_seed(8181+n*100003)
 return (int(torch.randint(chairs,(),generator=g)),int(torch.randint(lamps,(),generator=g)),bool(torch.rand((),generator=g)<.5),bool(torch.rand((),generator=g)<.5))
