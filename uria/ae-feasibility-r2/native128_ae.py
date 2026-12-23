"""Own 128x128 reconstruction-only feasibility AE. No text/latent diffusion generation."""
import argparse,hashlib,json,random,time,resource
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
import torch
from torch import nn
from torch.nn import functional as F
SEED=320113
PARAMS=124932
def conv(a,b,k=3,s=1,p=1):return nn.Conv2d(a,b,k,stride=s,padding=p,bias=True)
def block(a,b,s=1):return nn.Sequential(conv(a,b,s=s),nn.GroupNorm(4,b),nn.SiLU())
class AE(nn.Module):
 def __init__(self):
  super().__init__()
  self.encoder=nn.Sequential(block(3,24,2),block(24,48,2),block(48,64),block(64,64),conv(64,12,1,1,0))
  self.dec1=nn.Sequential(block(12,64),block(64,48))
  self.dec2=nn.Sequential(block(48,24),conv(24,12),nn.PixelShuffle(2),conv(3,3),nn.Sigmoid())
 def forward(self,x):
  z=self.encoder(x);assert z.shape[1:]==(12,32,32)
  y=self.dec2(F.interpolate(self.dec1(z),scale_factor=2,mode='bilinear',align_corners=False))
  assert y.shape==x.shape;return y,z
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def edge_mae(a,b):
 return .5*((a[:,:,:,1:]-a[:,:,:,:-1]-(b[:,:,:,1:]-b[:,:,:,:-1])).abs().mean()+(a[:,:,1:,:]-a[:,:,:-1,:]-(b[:,:,1:,:]-b[:,:,:-1,:])).abs().mean())
def objective(a,b):return F.l1_loss(a,b)+.1*edge_mae(a,b)
def resize_baseline(x):return F.interpolate(F.interpolate(x,size=(64,64),mode='bilinear',align_corners=False,antialias=True),size=(128,128),mode='bilinear',align_corners=False)
def ssim(x,y):
 g=torch.arange(11,device=x.device,dtype=x.dtype)-5;g=torch.exp(-g.square()/(2*1.5**2));g=g/g.sum();k=(g[:,None]*g[None,:])[None,None].expand(3,1,11,11)
 def f(v):return F.conv2d(v,k,groups=3)
 ux,uy=f(x),f(y);vx=(f(x*x)-ux*ux).clamp_min(0);vy=(f(y*y)-uy*uy).clamp_min(0);cov=f(x*y)-ux*uy
 return float((((2*ux*uy+.01**2)*(2*cov+.03**2))/((ux*ux+uy*uy+.01**2)*(vx+vy+.03**2)).clamp_min(1e-12)).mean())
def metrics(y,x):
 mse=float(F.mse_loss(y,x));return dict(psnr=-10*np.log10(max(mse,1e-12)),ssim=ssim(y,x),edge_mae=float(edge_mae(y,x)),mae=float(F.l1_loss(y,x)))
def to_png(x):return Image.fromarray((x[0].detach().cpu().permute(1,2,0).clamp(0,1)*255).round().to(torch.uint8).numpy(),'RGB')
def load_data(manifest,data,split):
 m=json.load(open(manifest));rows=m['rows'];chosen=[r for r in rows if r['split']==split]
 assert len({r['id'] for r in rows})==len(rows) and len({r['source_sha256'] for r in rows})==len(rows)
 groups={s:{r['group'] for r in rows if r['split']==s} for s in ('train','heldout')}
 assert not groups['train']&groups['heldout']
 if split=='train':assert len(chosen)>=48 and len(groups['train'])>=24 and all(r['split']=='train' for r in rows),'public CI manifest train-only'
 else:assert len(chosen)>=16 and len(groups['heldout'])>=16
 images=[]
 for r in chosen:
  p=Path(data)/(r['id']+'.png');assert sha(p)==r['normalized_sha256'];im=Image.open(p).convert('RGB');assert im.size==(128,128)
  x=torch.from_numpy(np.asarray(im,dtype=np.float32).copy()).permute(2,0,1)/255;images.append((r,x))
 return images
def train(a):
 torch.manual_seed(SEED);rng=random.Random(SEED);g=torch.Generator().manual_seed(SEED)
 pool=load_data(a.manifest,a.data,'train');m=AE();assert sum(p.numel() for p in m.parameters())==PARAMS
 initial=hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in m.parameters())).hexdigest();opt=torch.optim.AdamW(m.parameters(),lr=7e-4,foreach=False)
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True);start=time.monotonic();seconds=0;losses=[];seen=set();n=0
 for i in range(a.steps):
  if i and (seconds>=a.seconds or time.monotonic()-start>=a.seconds+60):break
  ids=[rng.randrange(len(pool)) for _ in range(a.batch)];xs=[]
  for j in ids:
   r,x=pool[j];seen.add(r['id']);xs.append(x.flip(2) if rng.random()<.5 else x)
  x=torch.stack(xs);t=time.monotonic();opt.zero_grad(set_to_none=True);pred,z=m(x);loss=objective(pred,x);assert torch.isfinite(loss);loss.backward();gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);assert gn>0;opt.step();seconds+=time.monotonic()-t;losses.append(float(loss.detach()));n=i+1
  if n==1 or n%100==0 or n==a.steps:print('AE128_STEP',n,'loss',sum(losses[-100:])/len(losses[-100:]),'grad',float(gn),'optimizer_seconds',seconds,flush=True)
 assert n>0
 checkpoint=out/'uria-ae-native128-candidate-fp32.pt';torch.save(dict(format='uria-native128-ae-v1',weights=m.state_dict(),parameters=PARAMS,latent=(12,32,32),steps=n,initial_sha256=initial,manifest_sha256=sha(a.manifest)),checkpoint)
 report=dict(steps=n,optimizer_seconds=seconds,wall_seconds=time.monotonic()-start,parameters=PARAMS,latent_shape=[12,32,32],target_scalar_count=49152,latent_scalar_count=12288,unique_train_seen=len(seen),train_source_count=len(pool),manifest_sha256=sha(a.manifest),initial_sha256=initial,checkpoint_sha256=sha(checkpoint),peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,limitations='Reconstruction only; no text, no generation, no heldout source or prompts in public run. Scalar rate proxy, not compressed byte rate. Private independent evaluation required.')
 (out/'train-report.json').write_text(json.dumps(report,indent=2));print('AE128_TRAIN_COMPLETE',json.dumps(report),flush=True)
@torch.inference_mode()
def evaluate(a):
 # Only run with independent private heldout manifest; never public train workflow.
 pool=load_data(a.manifest,a.data,'heldout');assert a.checkpoint_sha and sha(a.checkpoint)==a.checkpoint_sha
 ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True);m=AE();m.load_state_dict(ck['weights'],strict=True);m.eval();assert sum(p.numel() for p in m.parameters())==PARAMS
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True);rows=[]
 for i,(r,x) in enumerate(pool):
  x=x[None];y,z=m(x);base=resize_baseline(x)
  for label,img in [('source',x),('ae',y),('baseline',base)]:to_png(img).save(out/f'{i:03}-{label}.png')
  rows.append(dict(index=i,id=r['id'],group=r['group'],ae=metrics(y,x),baseline=metrics(base,x)))
 metrics_names=('psnr','ssim','edge_mae','mae');summary={k:{m:float(np.mean([v[k][m] for v in rows])) for m in metrics_names} for k in ('ae','baseline')}
 (out/'heldout-report.json').write_text(json.dumps(dict(rows=rows,summary=summary,checkpoint_sha256=a.checkpoint_sha,limitations='Reconstruction of supplied image, not image generation. Scalar-rate proxy only; independent blinded recognizability required.'),indent=2))
 print('AE128_HELDOUT',json.dumps(summary),flush=True)
def main():
 p=argparse.ArgumentParser()
 for k in ('manifest','data','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--threads',type=int,default=4);p.add_argument('--batch',type=int,default=2);p.add_argument('--steps',type=int,default=300);p.add_argument('--seconds',type=int,default=720);p.add_argument('--checkpoint');p.add_argument('--checkpoint-sha');p.add_argument('--evaluate-only',action='store_true');a=p.parse_args()
 assert 1<=a.threads<=4 and 1<=a.batch<=2 and 1<=a.steps<=300 and 1<=a.seconds<=720;torch.set_num_threads(a.threads)
 evaluate(a) if a.evaluate_only else train(a)
if __name__=='__main__':main()
