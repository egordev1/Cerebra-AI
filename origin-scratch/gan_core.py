"""Own direct RGB64 GAN: no codec/source input in generator or sampler."""
import torch,time
from torch import nn
from torch.nn import functional as F
Z=64
PILOT=tuple(range(31801,31809))
HELD=tuple(range(31821,31829))
class Up(nn.Module):
 def __init__(self,a,b):
  super().__init__();self.conv=nn.Conv2d(a,b,3,padding=1);self.norm=nn.GroupNorm(4,b)
 def forward(self,x):return F.silu(self.norm(self.conv(F.interpolate(x,scale_factor=2,mode='nearest'))))
class Generator(nn.Module):
 def __init__(self):
  super().__init__();self.fc=nn.Linear(Z,128*4*4);self.up=nn.Sequential(Up(128,96),Up(96,64),Up(64,32),Up(32,16));self.rgb=nn.Conv2d(16,3,3,padding=1)
 def forward(self,z):
  if z.ndim!=2 or z.shape[1]!=Z:raise ValueError('latent')
  return torch.sigmoid(self.rgb(self.up(self.fc(z).reshape(-1,128,4,4))))
class Discriminator(nn.Module):
 def __init__(self):
  super().__init__()
  layers=[]
  for a,b in zip((3,32,64,96),(32,64,96,128)):
   layers.extend((nn.Conv2d(a,b,4,2,1),nn.LeakyReLU(.2)))
  self.conv=nn.Sequential(*layers);self.head=nn.Linear(128*4*4,1)
 def forward(self,x):
  if x.ndim!=4 or tuple(x.shape[1:])!=(3,64,64):raise ValueError('RGB64')
  # One scalar with learned weights across ALL 4x4 positions, not patch-only.
  return self.head(self.conv(x).flatten(1)).squeeze(1)
def models(seed=421):
 torch.manual_seed(seed);g=Generator();torch.manual_seed(seed+1);d=Discriminator();return g,d
def augmentation_params(n,rng):
 # One bounded distribution for real/fake, same per-row pair for D; independent draw for G.
 dx=torch.randint(-2,3,(n,),generator=rng);dy=torch.randint(-2,3,(n,),generator=rng)
 brightness=torch.rand(n,generator=rng)*.10-.05
 return dx,dy,brightness
def augment(x,params):
 dx,dy,b=params;n=len(x)
 if tuple(x.shape[1:])!=(3,64,64) or any(t.shape!=(n,) for t in (dx,dy,b)):raise ValueError('augment shape')
 # Replicate-pad + integer shift; avoids destructive crop / hard wrap and remains differentiable to pixels.
 pad=F.pad(x,(2,2,2,2),mode='replicate')
 shifted=torch.stack([pad[i,:,2+int(dy[i]):66+int(dy[i]),2+int(dx[i]):66+int(dx[i])] for i in range(n)])
 return (shifted+b[:,None,None,None].to(x)).clamp(0,1)
def d_loss(real,fake):return F.relu(1-real).mean()+F.relu(1+fake).mean()
def g_loss(fake):return -fake.mean()
def d_step(g,d,opt,real,z,params):
 g.requires_grad_(False);d.requires_grad_(True);g.zero_grad(set_to_none=True);opt.zero_grad(set_to_none=True)
 with torch.no_grad():fake=g(z)
 loss=d_loss(d(augment(real,params)),d(augment(fake,params)))
 if not torch.isfinite(loss):raise ValueError('nonfinite D loss')
 loss.backward();norm=torch.nn.utils.clip_grad_norm_(d.parameters(),5,error_if_nonfinite=True);assert float(norm)>0;opt.step()
 return float(loss.detach())
def g_step(g,d,opt,z,params):
 g.requires_grad_(True);d.requires_grad_(False);d.zero_grad(set_to_none=True);opt.zero_grad(set_to_none=True)
 loss=g_loss(d(augment(g(z),params)))
 if not torch.isfinite(loss):raise ValueError('nonfinite G loss')
 loss.backward();norm=torch.nn.utils.clip_grad_norm_(g.parameters(),5,error_if_nonfinite=True);assert float(norm)>0;opt.step()
 d.requires_grad_(True)
 return float(loss.detach())
def optimizers(g,d):
 # Equal learning rate, beta1=0 avoids stale momentum in adversarial game; beta2=.9.
 return (torch.optim.Adam(g.parameters(),lr=2e-4,betas=(0.,.9),foreach=False),torch.optim.Adam(d.parameters(),lr=2e-4,betas=(0.,.9),foreach=False))
def step(g,d,go,do,real,n):
 rng=torch.Generator().manual_seed(8181+n*100003);t=time.perf_counter();z=torch.randn(len(real),Z,generator=rng)
 dl=d_step(g,d,do,real,z,augmentation_params(len(real),rng));dseconds=time.perf_counter()-t
 t=time.perf_counter();z=torch.randn(len(real),Z,generator=rng);gl=g_step(g,d,go,z,augmentation_params(len(real),rng));gseconds=time.perf_counter()-t
 return {'d_loss':dl,'g_loss':gl,'d_seconds':dseconds,'g_seconds':gseconds}
@torch.inference_mode()
def sample(g,seeds):
 if g.training or not seeds or len(set(seeds))!=len(seeds):raise ValueError('eval, unique seeds')
 # Individual forward passes give exact seed/order/batch invariance.
 return torch.cat([g(torch.randn(1,Z,generator=torch.Generator().manual_seed(s))) for s in seeds])
