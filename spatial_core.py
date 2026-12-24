"""Matched K64 spatial codec: no changed learned parameter names or dimensions."""
import copy,hashlib,time,torch
from torch import nn
from torch.nn import functional as F
import vq_core as v
import scratch_core as c
class AsymmetricStrideOne(nn.Conv2d):
 def forward(self,x):
  return super().forward(F.pad(x,(1,2,1,2)))
def grid32(model):
 # Replace only spatial sampling operators; original state dict key indices preserved.
 m=copy.deepcopy(model)
 old=m.encoder[3]
 assert (old.in_channels,old.out_channels,old.kernel_size,old.stride,old.padding)==(32,48,(4,4),(2,2),(1,1))
 new=AsymmetricStrideOne(32,48,4,stride=1,padding=0)
 new.load_state_dict(old.state_dict(),strict=True)
 m.encoder[3]=new
 assert isinstance(m.decoder[6],nn.Upsample)
 m.decoder[6]=nn.Identity()
 assert list(m.state_dict())==list(model.state_dict()) and all(torch.equal(x,model.state_dict()[k]) for k,x in m.state_dict().items())
 return m
def clones(base):
 a=copy.deepcopy(base).requires_grad_(True);b=grid32(base).requires_grad_(True)
 assert c.tensor_hash(a)==c.tensor_hash(b)==c.tensor_hash(base)
 assert sum(p.numel() for p in a.parameters())==sum(p.numel() for p in b.parameters())==91763
 return a,b
@torch.inference_mode()
def fit_palette32(pool):
 if tuple(pool.shape)!=(128,3,64,64):raise ValueError('train-only128 pool')
 pts=F.avg_pool2d(pool,2).permute(0,2,3,1).reshape(-1,3)
 pal=v.kmeans(pts,k=64,seed=73,iterations=25)
 assert tuple(pal.shape)==(64,3) and torch.isfinite(pal).all() and (pal>=0).all() and (pal<=1).all()
 return pal
def palette32_reconstruct(x,pal):
 ids=v.nearest(F.avg_pool2d(x,2),pal);q=pal[ids].permute(0,3,1,2)
 return ids,F.interpolate(q,size=(64,64),mode='bilinear',align_corners=False)
def plan(n):
 if not 0<=n<800:raise ValueError('step')
 g=torch.Generator().manual_seed(8181+n*100003);u=torch.rand(4,generator=g,dtype=torch.float64);flip=torch.rand(4,generator=g)<.5
 h=hashlib.sha256(u.numpy().tobytes()+flip.numpy().tobytes()).hexdigest()
 return tuple((u*128).floor().long().tolist()),tuple(bool(x) for x in flip),h
def update(model,opt,x):
 start=time.perf_counter();model.train();opt.zero_grad(set_to_none=True);o=model(x);loss=v.objective(o,x)
 if not torch.isfinite(loss):raise ValueError('nonfinite loss')
 loss.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
 if float(gn)<=0:raise ValueError('zero gradient')
 opt.step()
 return dict(loss=float(loss.detach()),recon_mae=float(F.l1_loss(o['pred'].detach(),x)),grad_norm=float(gn),optimizer_seconds=time.perf_counter()-start)
