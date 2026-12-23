"""Fresh-scratch matched objective mechanism; no data fetch or automatic train."""
import pathlib,hashlib,copy,torch,urllib.parse
from torch.nn import functional as F
from PIL import Image
from uria_rgb64_model import RGB64Uria,tokenize,schedule
from uria_residual_model import UriaResidualAE
def tensor_hash(m):
 h=hashlib.sha256()
 for k,v in sorted(m.state_dict().items()):h.update(k.encode());h.update(v.detach().numpy().tobytes())
 return h.hexdigest()
def matched_models(seed):
 torch.manual_seed(seed);a=RGB64Uria();b=copy.deepcopy(a)
 assert sum(p.numel() for p in a.parameters())==1812563 and tensor_hash(a)==tensor_hash(b)
 return a,b
def freeze_decoder(d):
 d.eval().requires_grad_(False);return d
def plan_step(n,seed,n_a,n_b):
 if min(n_a,n_b)<1 or n<0:raise ValueError('bad step/population')
 g=torch.Generator().manual_seed(seed+n*100003)
 idx=torch.stack([torch.randint(0,n_a,(),generator=g),torch.randint(0,n_b,(),generator=g)])
 flip=torch.rand(2,generator=g)<.5
 lo,hi=(650,1000) if n%5<2 else (250,650) if n%5<4 else (0,250)
 t=torch.randint(lo,hi,(2,),generator=g);noise=torch.randn((2,3,64,64),generator=g);drop=torch.rand(2,generator=g)<.1
 return dict(indices=idx,flips=flip,timesteps=t,noise=noise,drop=drop)
def edge(a,b):
 return .5*((a[:,:,:,1:]-a[:,:,:,:-1]-(b[:,:,:,1:]-b[:,:,:,:-1])).abs().mean()+(a[:,:,1:,:]-a[:,:,:-1,:]-(b[:,:,1:,:]-b[:,:,:-1,:])).abs().mean())
def objective(a,b,arm):
 l=F.l1_loss(a,b)
 if arm=='A':return l
 if arm!='B':raise ValueError('arm must be A/B')
 x,y=F.avg_pool2d(a,4),F.avg_pool2d(b,4)
 return l+.25*F.l1_loss(x,y)+.1*edge(x,y)
@torch.inference_mode()
def sample(model,decoder,prompt,seed,steps=32):
 if not 2<=steps<=1000:raise ValueError('steps')
 model.eval();l=tokenize(prompt)[None];g=torch.Generator().manual_seed(seed);x=torch.randn(1,3,64,64,generator=g);bar=schedule();ts=torch.linspace(999,0,steps).round().long().tolist()
 for i,t in enumerate(ts):
  a=bar[t];prev=bar[ts[i+1]] if i+1<len(ts) else x.new_tensor(1);ti=torch.full((1,),t)
  u,c=model(torch.cat([x,x]),torch.cat([ti,ti]),torch.cat([torch.zeros_like(l),l])).chunk(2);x0=(u+2*(c-u)).clamp(-1,1);eps=(x-a.sqrt()*x0)/(1-a).sqrt().clamp(min=1e-8);x=prev.sqrt()*x0+(1-prev).sqrt()*eps
  if not torch.isfinite(x).all():raise ValueError('bad sample')
 return decoder.decode(F.pixel_unshuffle(((x.clamp(-1,1)+1)/2),2))
def valid_path(root,value):
 p=(root/value).resolve()
 if not p.is_relative_to(root.resolve()) or not p.is_file():raise ValueError('unapproved path')
 return p
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def validate(rows,root,classes):
 if len(classes)!=2 or len(set(classes))!=2:raise ValueError('classes')
 if not rows or len(set(x['id'] for x in rows))!=len(rows):raise ValueError('ids')
 if len(set(x['group'] for x in rows))!=len(rows):raise ValueError('groups: require one example per distinct group in this pilot')
 if len(set(x['source_sha256'] for x in rows))!=len(rows) or len(set(x['normalized_sha256'] for x in rows))!=len(rows):raise ValueError('duplicate hashes')
 for r in rows:
  if r['category'] not in classes or r['split'] not in ('train','dev','audit') or r['license'] not in ('CC BY 4.0','CC BY 2.0','CC0 1.0','Public domain') or not r['credit']:raise ValueError('metadata')
  u=urllib.parse.urlparse(r['source_url'])
  if u.scheme!='https' or not u.hostname or u.username:raise ValueError('source metadata')
  p=valid_path(root,r['normalized_path']);raw=valid_path(root,r['source_path'])
  if sha(p)!=r['normalized_sha256'] or sha(raw)!=r['source_sha256']:raise ValueError('hash mismatch')
  with Image.open(p) as im:
   if im.size!=(128,128) or im.mode!='RGB':raise ValueError('normalized shape')
 for sp,minn in [('train',8),('dev',4),('audit',4)]:
  for cl in classes:
   if sum(r['split']==sp and r['category']==cl for r in rows)<minn:raise ValueError('insufficient independent groups')
 return True
def update(model,opt,pool,labels,plan,arm):
 import time
 target=torch.stack([pool[i][int(plan['indices'][i])] for i in range(2)])
 target=torch.stack([target[i].flip(2) if bool(plan['flips'][i]) else target[i] for i in range(2)])
 t=plan['timesteps'];bar=schedule();a=bar[t,None,None,None];noisy=a.sqrt()*target+(1-a).sqrt()*plan['noise'];ids=labels.clone();ids[plan['drop']]=0
 h=hashlib.sha256()
 for v in (target,t,noisy,ids):h.update(v.detach().numpy().tobytes())
 start=time.perf_counter();model.train();opt.zero_grad(set_to_none=True);pred=model(noisy,t,ids);loss=objective(pred,target,arm)
 if not torch.isfinite(loss):raise ValueError('nonfinite loss')
 loss.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
 if float(gn)<=0:raise ValueError('zero gradient')
 opt.step()
 return dict(input_sha256=h.hexdigest(),loss=float(loss.detach()),plain_mae=float(F.l1_loss(pred.detach(),target)),grad_norm=float(gn),optimizer_seconds=time.perf_counter()-start)
