"""Synthesis Uria own latent diffusion pilot, 128px decoded from 12x32x32 latents."""
import math,hashlib,unicodedata,re,torch
from torch import nn
from torch.nn import functional as F
def tokenize(text):
 words=re.findall(r'[^\W_]+',unicodedata.normalize('NFKC',str(text)).lower().replace('ё','е'),flags=re.UNICODE)[:24]; features=[]
 for w in words:
  features.extend(['w:'+w]*2);q='^'+w+'$';features.extend('c:'+q[i:i+3] for i in range(len(q)-2))
 if not features:features=['w:<empty>']
 ids=[1+int.from_bytes(hashlib.blake2s(f.encode(),digest_size=4).digest(),'little')%1023 for f in features[:160]]
 return torch.tensor(ids+[0]*(160-len(ids)),dtype=torch.long)
def time_embedding(t,d=128):
 f=torch.exp(-math.log(10000)*torch.arange(d//2,device=t.device,dtype=torch.float32)/max(d//2-1,1)); a=t.float()[:,None]*f[None];return torch.cat((a.sin(),a.cos()),dim=-1)
class Block(nn.Module):
 def __init__(self,a,b):
  super().__init__();self.n1=nn.GroupNorm(8,a);self.c1=nn.Conv2d(a,b,3,padding=1);self.aff=nn.Linear(128,2*b);self.n2=nn.GroupNorm(8,b);self.c2=nn.Conv2d(b,b,3,padding=1);self.skip=nn.Identity() if a==b else nn.Conv2d(a,b,1)
 def forward(self,x,e):
  h=self.c1(F.silu(self.n1(x)));s,b=self.aff(e).chunk(2,-1);h=self.n2(h)*(1+s[:,:,None,None])+b[:,:,None,None];return self.skip(x)+self.c2(F.silu(h))
class LatentUria(nn.Module):
 def __init__(self):
  super().__init__();self.words=nn.Embedding(1024,128,padding_idx=0);self.text=nn.Sequential(nn.Linear(128,128),nn.SiLU(),nn.Linear(128,128));self.time=nn.Sequential(nn.Linear(128,256),nn.SiLU(),nn.Linear(256,128));self.inp=nn.Conv2d(12,48,3,padding=1)
  self.r1=Block(48,48);self.d1=nn.Conv2d(48,96,3,stride=2,padding=1);self.r2=Block(96,96);self.d2=nn.Conv2d(96,128,3,stride=2,padding=1);self.mid1=Block(128,128);self.mid2=Block(128,128);self.up2=nn.Conv2d(128,96,3,padding=1);self.r3=Block(192,96);self.up1=nn.Conv2d(96,48,3,padding=1);self.r4=Block(96,48);self.out=nn.Sequential(nn.GroupNorm(8,48),nn.SiLU(),nn.Conv2d(48,12,3,padding=1))
 def forward(self,x,t,ids):
  mask=ids.ne(0).unsqueeze(-1);e=(self.words(ids)*mask).sum(1)/mask.sum(1).clamp(min=1);e=self.time(time_embedding(t))+self.text(e)
  s1=self.r1(self.inp(x),e);s2=self.r2(self.d1(s1),e);h=self.mid2(self.mid1(self.d2(s2),e),e);h=self.r3(torch.cat((self.up2(F.interpolate(h,scale_factor=2,mode='nearest')),s2),1),e);h=self.r4(torch.cat((self.up1(F.interpolate(h,scale_factor=2,mode='nearest')),s1),1),e);return self.out(h)
def schedule():return torch.cumprod(1-torch.linspace(.0001,.02,1000),dim=0)
