import json,pathlib,torch,numpy as np,hashlib,time,random,statistics,sys
from PIL import Image,ImageDraw
from torch.nn import functional as F
from uria_rgb64_model import RGB64Uria,tokenize,schedule
R=pathlib.Path(__file__).parent;sys.path.insert(0,str(R.parent)); OUT=R/'runs'/'uria-rgb64-four-source-001'; OUT.mkdir(parents=True,exist_ok=False);log=OUT/'training.log'
from uria_residual_model import UriaResidualAE
def say(*args):
 s=' '.join(map(str,args));print(s,flush=True)
 with log.open('a',encoding='utf-8') as f:f.write(s+'\n')
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
rows=json.loads((R/'gradual-sources.json').read_text(encoding='utf-8'))['rows']
assert len(rows)==4 and len({r['group'] for r in rows})==4
assert [(r['category'],r['role']) for r in rows]==[('apple','parent'),('apple','new'),('cup','parent'),('cup','new')]
CP=R.parent/'uria-residual-native128-candidate.pt';assert sha(CP)=='359e285e680318ed7d084399f36cf7afb90593bfc013e6998e72d1f36bbaed12';dec=UriaResidualAE();dec.load_state_dict(torch.load(CP,map_location='cpu',weights_only=True)['weights'],strict=True);dec.eval();dec.requires_grad_(False)
parent=R/'uria-rgb64-detail-candidate.pt';assert sha(parent)=='c88b4661e82ceacd479f896ed91b8d1ed21c5bf0543ab8bb85e2de0a499702ef';parentck=torch.load(parent,map_location='cpu',weights_only=True);m=RGB64Uria();m.load_state_dict(parentck['denoiser'],strict=True);P=sum(p.numel() for p in m.parameters());classes=['apple','cup'];prompts=['фотография яблока','фотография чашки'];labels=torch.stack([tokenize(s) for s in prompts]);seed=104973;torch.manual_seed(seed);g=torch.Generator().manual_seed(seed+1);rng=random.Random(seed+2);torch.set_num_threads(4);optim=torch.optim.AdamW(m.parameters(),lr=1e-4,foreach=False);bar=schedule();pool=[]
for cl in classes:
 images=[]
 for r in [r for r in rows if r['category']==cl]:
  p=R/'four-source-cache'/(r['id']+'.png');assert sha(p)==r['normalized_sha256'];x=torch.from_numpy(np.array(Image.open(p).convert('RGB'),dtype=np.float32)).permute(2,0,1)/255;images.append(x)
 pool.append(F.interpolate(torch.stack(images),size=64,mode='bilinear',align_corners=False,antialias=True)*2-1)
assert all(x.shape==(2,3,64,64) for x in pool)
with torch.inference_mode():
 probe=m(torch.zeros((2,3,64,64)),torch.tensor([999,500]),labels)
 assert probe.shape==(2,3,64,64) and torch.isfinite(probe).all()
 assert dec.decode(F.pixel_unshuffle(((probe+1)/2).clamp(0,1),2)).shape==(2,3,128,128)
 assert P==parentck['params'] and not any(p.requires_grad for p in dec.parameters())
print('URIA_FOUR_SOURCE_STRUCTURAL_PASS',P,flush=True)
say('URIA FOUR SOURCE CURRICULUM',P,'params; 50% replay of original two; 50% incremental two; max1200 steps/600 optimizer sec')
def edge(a,b):return .5*((a[:,:,:,1:]-a[:,:,:,:-1]-(b[:,:,:,1:]-b[:,:,:,:-1])).abs().mean()+(a[:,:,1:,:]-a[:,:,:-1,:]-(b[:,:,1:,:]-b[:,:,:-1,:])).abs().mean())
def im(z):
 with torch.inference_mode(): out=dec.decode(F.pixel_unshuffle(((z+1)/2).clamp(0,1),2));return Image.fromarray((out[0].permute(1,2,0).clamp(0,1)*255).round().to(torch.uint8).numpy(),'RGB')
@torch.inference_mode()
def sample(model,cl,seed,steps=32):
 model.eval();l=labels[cl:cl+1];g=torch.Generator().manual_seed(seed);x=torch.randn((1,3,64,64),generator=g);ts=torch.linspace(999,0,steps).round().long().tolist()
 for i,t in enumerate(ts):
  a=bar[t];prev=bar[ts[i+1]] if i+1<len(ts) else x.new_tensor(1);ti=torch.full((1,),t);u,c=model(torch.cat([x,x]),torch.cat([ti,ti]),torch.cat([torch.zeros_like(l),l])).chunk(2);x0=(u+2*(c-u)).clamp(-1,1);eps=(x-a.sqrt()*x0)/(1-a).sqrt().clamp(min=1e-8);x=prev.sqrt()*x0+(1-prev).sqrt()*eps;assert torch.isfinite(x).all()
 model.train();return im(x.clamp(-1,1)),x.detach().clamp(-1,1)
def montage(imgs,path,cols=4,labels0=None):
 rows=(len(imgs)+cols-1)//cols;c=Image.new('RGB',(cols*148,rows*156),(15,19,25));d=ImageDraw.Draw(c)
 for i,img in enumerate(imgs):xx=i%cols*148+10;yy=i//cols*156+4;c.paste(img,(xx,yy));d.text((xx,yy+130),labels0[i] if labels0 else str(i+1),fill='white')
 c.save(path)
def checkpoint(n,tag):
 path=OUT/f'uria-rgb64-{tag}.pt';torch.save({'format':'synthesis-uria-rgb64-four-source-v1','denoiser':m.state_dict(),'params':P,'steps':n,'prompts':prompts,'parent_sha256':sha(parent),'decoder_sha256':sha(CP)},path);return path
start=time.monotonic();seconds=0;limit=600;n=0;hist=[];next_save=60;snaps=[]
try:
 while n<1200 and seconds<limit and time.monotonic()-start<660:
  idx=[n%2,n%2];order=[0,1] if rng.random()<.5 else [1,0];target=torch.stack([pool[c][idx[c]].flip(2) if rng.random()<.5 else pool[c][idx[c]] for c in order]);
  if n%5<2:t=torch.randint(650,1000,(2,),generator=g)
  elif n%5<4:t=torch.randint(250,650,(2,),generator=g)
  else:t=torch.randint(0,250,(2,),generator=g)
  a=bar[t,None,None,None];eps=torch.randn(target.shape,generator=g);noisy=a.sqrt()*target+(1-a).sqrt()*eps;ids=labels[order].clone();ids[torch.rand((2,),generator=g)<.10]=0;t0=time.perf_counter();optim.zero_grad(set_to_none=True);pred=m(noisy,t,ids);loss=F.l1_loss(pred,target)+.3*edge(pred,target);assert torch.isfinite(loss);loss.backward();gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);assert float(gn)>0;optim.step();seconds+=time.perf_counter()-t0;n+=1;hist.append(float(loss.detach()))
  if n==1:say('URIA_FOUR_SOURCE_FIRST_FINITE_GRADIENT',float(gn))
  if n==1 or n%100==0:say('STEP',n,'loss',round(float(np.mean(hist[-100:])),5),'optimizer',round(seconds,2),'/600 sec')
  if False: # no intermediate selection or artifact
   stamp=next_save;f=checkpoint(n,f'checkpoint-{stamp}s');imgs=[sample(m,c,30200)[0] for c in range(2)];montage(imgs,OUT/f'preview-{stamp}s.png',cols=2,labels0=['apple','cup']);(OUT/'latest-preview.png').write_bytes((OUT/f'preview-{stamp}s.png').read_bytes());snaps.append({'step':n,'optimizer_seconds':seconds,'checkpoint_sha256':sha(f)});say('CHECKPOINT',stamp,'sec, actual preview',OUT/'latest-preview.png');next_save+=60
except KeyboardInterrupt:
 f=checkpoint(n,'interrupted');say('Stopped by user; checkpoint saved',f);raise SystemExit(130)
assert n>0;training_wall=time.monotonic()-start;ck=checkpoint(n,'transfer-candidate');say('TRAINING COMPLETE',n,'steps',round(seconds,3),'optimizer seconds. Frozen SHA',sha(ck));say('Now actual seed-pair generation; no original photo provided.')
# Compare frozen parent with new transfer on same eight fresh seeds. Never select a candidate using these outcomes.
old=RGB64Uria();old.load_state_dict(parentck['denoiser']);results=[];imgs=[];states={};train64=torch.cat(pool);seedlist=list(range(30631,30639));
for name,mod in [('parent',old),('transfer',m)]:
 for s in seedlist:
  for cl in range(2):
   image,z=sample(mod,cl,s);states.setdefault((name,cl),[]).append(z.cpu());idx=len(results);fn=OUT/f'{name}-{s}-{classes[cl]}.png';image.save(fn);imgs.append(image);mse=float(((train64-z)**2).mean((1,2,3)).min());results.append({'index':idx,'model':name,'seed':s,'class':classes[cl],'sha256':sha(fn),'nearest_train_rgb64_mse':mse,'exact_copy':mse==0.0})
  say('EVAL',name,s,'complete')
order=list(range(len(results)));random.Random(69102).shuffle(order);key=[]
for j in range(0,len(order),8):
 q=order[j:j+8];montage([imgs[i] for i in q],OUT/f'blind-generation-{j//8+1}.png',cols=4,labels0=[f'ID {j+k+1:02}' for k in range(len(q))]);key.extend({'id':j+k+1,**results[i]} for k,i in enumerate(q))
(OUT/'blind-key-private.json').write_text(json.dumps(key));montage(imgs[16:],OUT/'actual-transfer-generated.png',cols=4,labels0=[f'{r["class"]} {r["seed"]}' for r in results[16:]])
variation={name:{classes[cl]:float(np.mean([float((a-b).square().mean()) for i,a in enumerate(states[(name,cl)]) for b in states[(name,cl)][i+1:]])) for cl in range(2)} for name in ('parent','transfer')}
rep={'schema':'rgb64-four-source-curriculum-v1','params':P,'train_photos':4,'steps':n,'optimizer_seconds':seconds,'training_wall_seconds':training_wall,'evaluation_wall_seconds':time.monotonic()-start-training_wall,'within_class_pairwise_rgb64_mse':variation,'parent_sha256':sha(parent),'decoder_sha256':sha(CP),'checkpoint_sha256':sha(ck),'parent_replay_steps':(n+1)//2,'new_pair_steps':n//2,'checkpoints':snaps,'loss_history':hist,'exact_train_copy_count':sum(x['exact_copy'] for x in results),'gate':'at least 7/8 recognizable per class, at least 6/8 complete pairs; blinded visible distinct object structure and variation versus parent required, no exact train copies. Small dataset, not universal generation.'};(OUT/'raw-report-private.json').write_text(json.dumps(rep,indent=2));say('URIA_FOUR_SOURCE_FINAL',json.dumps({k:v for k,v in rep.items() if k!='loss_history'}));say('Four-source run and evaluation complete. Independent blind review pending.')
