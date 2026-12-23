"""Exact-caption learned two-vector experiment. All original weights frozen."""
import json,sys,pathlib,torch,numpy as np,hashlib,time,random
from PIL import Image,ImageDraw
from torch.nn import functional as F
from torch import nn
from uria_rgb64_model import RGB64Uria,tokenize,schedule
from uria_latent_model import time_embedding
R=pathlib.Path(__file__).parent;sys.path.insert(0,str(R.parent))
from uria_residual_model import UriaResidualAE
OUT=R/'runs'/'uria-origin-spatial-lesson';OUT.mkdir(parents=True,exist_ok=False)
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def say(*x):print(*x,flush=True)
rows=json.loads((R/'spatial-sources.json').read_text(encoding='utf-8'))['rows']
assert len(rows)==2 and len({r['group'] for r in rows})==2
assert [r['category'] for r in rows]==['apple','cup']
classes=['apple','cup'];old_prompts=['фотография яблока','фотография чашки'];new_prompts=[r['caption'] for r in rows];labels=torch.stack([tokenize(s) for s in old_prompts])
parent=R/'uria-rgb64-detail-candidate.pt';decoder=R.parent/'uria-residual-native128-candidate.pt'
assert sha(parent)=='c88b4661e82ceacd479f896ed91b8d1ed21c5bf0543ab8bb85e2de0a499702ef'
assert sha(decoder)=='359e285e680318ed7d084399f36cf7afb90593bfc013e6998e72d1f36bbaed12'
torch.set_num_threads(4);torch.manual_seed(117231)
m=RGB64Uria();ck=torch.load(parent,map_location='cpu',weights_only=True);m.load_state_dict(ck['denoiser'],strict=True);m.eval().requires_grad_(False)
dec=UriaResidualAE();dec.load_state_dict(torch.load(decoder,map_location='cpu',weights_only=True)['weights'],strict=True);dec.eval().requires_grad_(False)
class SpatialResidual(nn.Module):
 def __init__(self,pooled=False):
  super().__init__();self.pooled=pooled;self.down=nn.Conv2d(128,16,1);self.mix=nn.Conv2d(16,16,3,padding=1);self.up=nn.Conv2d(16,128,1)
  self.variant=nn.Embedding(2,32);self.tproj=nn.Linear(128,32)
  nn.init.zeros_(self.up.weight);nn.init.zeros_(self.up.bias)
 def forward(self,x,t,variant):
  h=F.avg_pool2d(x,2) if self.pooled else x
  h=self.down(h);scale,bias=(self.variant(variant)+self.tproj(time_embedding(t))).chunk(2,1)
  h=self.mix(F.silu(h*(1+scale[:,:,None,None])+bias[:,:,None,None]));h=self.up(F.silu(h))
  if self.pooled:h=F.interpolate(h,size=x.shape[-2:],mode='bilinear',align_corners=False)
  assert h.shape==x.shape
  return h
adapter=nn.ModuleList([SpatialResidual(False),SpatialResidual(True)]);P=sum(p.numel() for p in adapter.parameters());assert P==21504 and P<200000
opt=torch.optim.AdamW(adapter.parameters(),lr=3e-4,foreach=False,weight_decay=0)
assert not any(p.requires_grad for p in list(m.parameters())+list(dec.parameters()))
def state_hash(model):
 h=hashlib.sha256()
 for k,v in sorted(model.state_dict().items()):h.update(k.encode());h.update(v.detach().numpy().tobytes())
 return h.hexdigest()
parent_state=state_hash(m);decoder_state=state_hash(dec)
# Existing original prompts go directly through exactly original forward. New exact caption gets a separate learned condition residual.
def forward(x,t,ids,variant=None):
 if variant is None:return m(x,t,ids)
 mask=ids.ne(0).unsqueeze(-1);e=(m.words(ids)*mask).sum(1)/mask.sum(1).clamp(min=1)
 e=m.time(time_embedding(t))+m.text(e)
 s1=m.r1(m.inp(x),e);s2=m.r2(m.d1(s1),e);h=m.mid1(m.d2(s2),e);h=h+adapter[0](h,t,variant);h=m.mid2(h,e);h=h+adapter[1](h,t,variant);h=m.r3(torch.cat((m.up2(F.interpolate(h,scale_factor=2,mode='nearest')),s2),1),e);h=m.r4(torch.cat((m.up1(F.interpolate(h,scale_factor=2,mode='nearest')),s1),1),e)
 return torch.tanh(m.out(h))
def route(prompt):
 if prompt in old_prompts:return old_prompts.index(prompt),None
 if prompt in new_prompts:
  i=new_prompts.index(prompt);return i,i
 raise ValueError('Only exact four experimental captions supported')
def edge(a,b):return .5*((a[:,:,:,1:]-a[:,:,:,:-1]-(b[:,:,:,1:]-b[:,:,:,:-1])).abs().mean()+(a[:,:,1:,:]-a[:,:,:-1,:]-(b[:,:,1:,:]-b[:,:,:-1,:])).abs().mean())
target=[]
for r in rows:
 p=R/'spatial-source-cache'/(r['id']+'.png');assert sha(p)==r['normalized_sha256'];target.append(torch.from_numpy(np.array(Image.open(p).convert('RGB'),dtype=np.float32)).permute(2,0,1)/255)
target=F.interpolate(torch.stack(target),size=64,mode='bilinear',align_corners=False,antialias=True)*2-1
assert target.shape==(2,3,64,64)
g=torch.Generator().manual_seed(117232);bar=schedule();variants=torch.tensor([0,1]);probe=torch.randn((2,3,64,64),generator=torch.Generator().manual_seed(117233));ti=torch.tensor([999,500])
with torch.inference_mode():
 reference=m(probe,ti,labels);assert reference.shape==(2,3,64,64) and torch.isfinite(reference).all()
 assert torch.equal(forward(probe,ti,labels),reference) and torch.equal(forward(probe,ti,labels,variants),reference)
 assert dec.decode(F.pixel_unshuffle(((reference+1)/2).clamp(0,1),2)).shape==(2,3,128,128)
say('URIA_ORIGIN_SPATIAL_STRUCTURAL_PASS',P,parent_state,decoder_state)
@torch.inference_mode()
def oracle(use_adapter):
 scores=[[],[]]
 for tval in (500,850):
  for seed0 in (118301,118302):
   t=torch.full((2,),tval);a=bar[t,None,None,None];eps=torch.randn(target.shape,generator=torch.Generator().manual_seed(seed0));noisy=a.sqrt()*target+(1-a).sqrt()*eps
   pred=forward(noisy,t,labels,variants if use_adapter else None)
   assert torch.isfinite(pred).all()
   for j in range(2):scores[j].append(float(F.l1_loss(pred[j:j+1],target[j:j+1])+.3*edge(pred[j:j+1],target[j:j+1])))
 return [sum(x)/len(x) for x in scores]
oracle_before=oracle(False);assert oracle(True)==oracle_before
say('URIA_ORIGIN_SPATIAL_ORACLE_BASE',oracle_before)
oracle_after=None;oracle_pass=False
history=[];total=0;start=time.monotonic();n=0
for i in range(800):
 if total>=600 or time.monotonic()-start>=660:break
 if i%5<2:t=torch.randint(650,1000,(2,),generator=g)
 elif i%5<4:t=torch.randint(250,650,(2,),generator=g)
 else:t=torch.randint(0,250,(2,),generator=g)
 x=target.clone();flip=torch.rand(2,generator=g)<.5
 for j in range(2):
  if flip[j]:x[j]=x[j].flip(2)
 a=bar[t,None,None,None];eps=torch.randn(x.shape,generator=g);noisy=a.sqrt()*x+(1-a).sqrt()*eps
 t0=time.perf_counter();opt.zero_grad(set_to_none=True);pred=forward(noisy,t,labels,variants);loss=F.l1_loss(pred,x)+.3*edge(pred,x);assert torch.isfinite(loss);loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in adapter.parameters());assert all(float(a.up.weight.grad.abs().sum())>0 for a in adapter)
 gn=torch.nn.utils.clip_grad_norm_(adapter.parameters(),1,error_if_nonfinite=True);opt.step();assert all(torch.isfinite(p).all() for p in adapter.parameters())
 total+=time.perf_counter()-t0;n=i+1;history.append(float(loss.detach()))
 if n==1:say('URIA_ADAPTER_FIRST_FINITE_GRADIENT',float(gn),[float(a.up.weight.grad.abs().sum()) for a in adapter])
 if n==1 or n%100==0:say('STEP',n,'loss',sum(history[-100:])/len(history[-100:]),'optimizer_seconds',total)
 if n==150:
  oracle_after=oracle(True);oracle_pass=(sum(oracle_after)<=.95*sum(oracle_before) and all(a<=b for a,b in zip(oracle_after,oracle_before)))
  say('URIA_ORIGIN_SPATIAL_ORACLE_GATE',oracle_before,oracle_after,oracle_pass)
  if not oracle_pass:break
assert n>0 and state_hash(m)==parent_state and state_hash(dec)==decoder_state
with torch.inference_mode():assert torch.equal(forward(probe,ti,labels),reference)
path=OUT/'uria-spatial-adapter.pt';torch.save(dict(format='uria-origin-spatial-residual',adapter=adapter.state_dict(),old_prompts=old_prompts,new_prompts=new_prompts,parent_sha256=sha(parent),decoder_sha256=sha(decoder),steps=n),path)
train_wall=time.monotonic()-start;say('URIA_ADAPTER_FROZEN',sha(path),n,total)
if not oracle_pass:
 rep=dict(schema='uria-origin-spatial-residual',steps=n,optimizer_seconds=total,training_wall_seconds=train_wall,trainable_params=P,oracle_before=oracle_before,oracle_after=oracle_after,oracle_pass=False,old_logits_exact=True,old_generation_parity=None,adapter_sha256=sha(path),loss_history=history,decision='Stopped at predeclared oracle gate; no free-generation evaluation, never promoted')
 (OUT/'report.json').write_text(json.dumps(rep,indent=2));say('URIA_ORIGIN_SPATIAL_FINAL',json.dumps({k:v for k,v in rep.items() if k!='loss_history'}));raise SystemExit(0)
@torch.inference_mode()
def sample(prompt,seed,direct=False):
 cl,var=route(prompt);l=labels[cl:cl+1];g0=torch.Generator().manual_seed(seed);x=torch.randn((1,3,64,64),generator=g0);ts=torch.linspace(999,0,32).round().long().tolist()
 for i,t in enumerate(ts):
  a=bar[t];prev=bar[ts[i+1]] if i+1<len(ts) else x.new_tensor(1);ti=torch.full((1,),t)
  # Original route retains exact paired CFG evaluation of the original implementation.
  if var is None:
   fn=m if direct else forward;u,c=fn(torch.cat([x,x]),torch.cat([ti,ti]),torch.cat([torch.zeros_like(l),l])).chunk(2)
  else:
   u=m(x,ti,torch.zeros_like(l));c=forward(x,ti,l,torch.tensor([var]))
  x0=(u+2*(c-u)).clamp(-1,1);eps=(x-a.sqrt()*x0)/(1-a).sqrt().clamp(min=1e-8);x=prev.sqrt()*x0+(1-prev).sqrt()*eps;assert torch.isfinite(x).all()
 z=x.clamp(-1,1);out=dec.decode(F.pixel_unshuffle(((z+1)/2).clamp(0,1),2));return (out[0].permute(1,2,0).clamp(0,1)*255).round().to(torch.uint8).numpy(),z
imgs=[];keys=[];parity=0;copies=0
for seed in range(30851,30859):
 for cl in range(2):
  a,z=sample(old_prompts[cl],seed,direct=True);b,z2=sample(old_prompts[cl],seed)
  assert np.array_equal(a,b) and torch.equal(z,z2);parity+=1
  c,z3=sample(new_prompts[cl],seed);copies+=int(any(torch.equal(z3[0],x) for x in target))
  for method,arr in [('base',a),('adapter',c)]:
   img=Image.fromarray(arr,'RGB');fn=OUT/f'{method}-{seed}-{classes[cl]}.png';img.save(fn);imgs.append(img);keys.append(dict(method=method,seed=seed,cls=classes[cl],sha256=sha(fn)))
order=list(range(32));random.Random(118234).shuffle(order);key=[]
for j in range(0,32,8):
 sheet=Image.new('RGB',(4*148,2*156),(15,19,25));d=ImageDraw.Draw(sheet)
 for h,i in enumerate(order[j:j+8]):
  x=h%4*148+10;y=h//4*156+4;sheet.paste(imgs[i],(x,y));d.text((x,y+130),f'ID {j+h+1:02}',fill='white');key.append(dict(id=j+h+1,**keys[i]))
 sheet.save(OUT/f'blind-generation-{j//8+1}.png')
(OUT/'blind-key.json').write_text(json.dumps(key))
rep=dict(schema='uria-origin-spatial-residual',steps=n,optimizer_seconds=total,training_wall_seconds=train_wall,evaluation_wall_seconds=time.monotonic()-start-train_wall,trainable_params=P,oracle_before=oracle_before,oracle_after=oracle_after,oracle_pass=oracle_pass,frozen_parent_params=sum(p.numel() for p in m.parameters()),parent_sha256=sha(parent),decoder_sha256=sha(decoder),adapter_sha256=sha(path),parent_state_hash=parent_state,decoder_state_hash=decoder_state,old_logits_exact=True,old_generation_parity=parity,exact_train_copy_count=copies,loss_history=history,limits='Two exact new captions and two preserved original captions; no unrestricted text or diversity claim. Require blind label/attributes and paired seed gate.')
(OUT/'report.json').write_text(json.dumps(rep,indent=2));say('URIA_ADAPTER_FINAL',json.dumps({k:v for k,v in rep.items() if k!='loss_history'}))
