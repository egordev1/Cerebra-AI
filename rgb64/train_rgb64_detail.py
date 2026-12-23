import json,pathlib,torch,numpy as np,hashlib,time,random
from PIL import Image,ImageDraw
from torch.nn import functional as F
from uria_rgb64_model import RGB64Uria,tokenize,schedule
from uria_residual_model import UriaResidualAE
R=pathlib.Path(__file__).parent; OUT=R/'runs'/'uria-rgb64-detail-001'; OUT.mkdir(parents=True,exist_ok=False);log=OUT/'training.log'
def say(*args):
 s=' '.join(map(str,args));print(s,flush=True)
 with log.open('a',encoding='utf-8') as f:f.write(s+'\n')
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
plan=json.loads((R/'private-data-plan.json').read_text(encoding='utf-8')); assert sha(R/'private-data-plan.json')=='9f5662a0741b378e5d041fd6768135e043ab397fe17928e05464edd332d5b423'
CP=R/'runs'/'uria-residual-local-001'/'uria-residual-native128-candidate.pt';assert sha(CP)=='359e285e680318ed7d084399f36cf7afb90593bfc013e6998e72d1f36bbaed12';dec=UriaResidualAE();dec.load_state_dict(torch.load(CP,map_location='cpu',weights_only=True)['weights']);dec.eval();dec.requires_grad_(False)
# Two actual training sources selected on visible complete object shape, not on model outputs.
source_rows=[[r for r in plan['train'] if r['category']=='apple'][3],[r for r in plan['train'] if r['category']=='cup'][4]]; assert source_rows[0]['group']!=source_rows[1]['group']
target=[];original=[]
for r in source_rows:
 p=R/r['path'];assert sha(p)==r['sha256'];x=torch.from_numpy(np.array(Image.open(p).convert('RGB'),dtype=np.float32)).permute(2,0,1)/255;original.append(x)
x=torch.stack(original);target=F.interpolate(x,size=64,mode='bilinear',align_corners=False,antialias=True)*2-1; assert target.shape==(2,3,64,64)
prompts=['фотография яблока','фотография чашки'];labels=torch.stack([tokenize(s) for s in prompts]); seed=83952;steps=800;torch.manual_seed(seed);g=torch.Generator().manual_seed(seed+1);torch.set_num_threads(4);m=RGB64Uria();parent=R/'runs'/'uria-rgb64-sanity-001'/'uria-rgb64-sanity-candidate.pt';assert sha(parent)=='d1301789abfca57184deb0ce2964a7be2d7ca416637fa6dc1614d514e79b7698';m.load_state_dict(torch.load(parent,map_location='cpu',weights_only=True)['denoiser'],strict=True);P=sum(p.numel() for p in m.parameters());optim=torch.optim.AdamW(m.parameters(),lr=3e-4,foreach=False);bar=schedule();t_total=0;history=[]
say('URIA RGB64 x0 SANITY | TWO REAL TRAINING PHOTOS | Own denoiser',P,'parameters');say('Memorization feasibility only. This is not generalization. 800 detail updates max, CPU4, native128 decoded via frozen codec.');say('Training actual clean-image prediction; final sampling starts from Gaussian noise.')
def edge(a,b):return .5*((a[:,:,:,1:]-a[:,:,:,:-1]-(b[:,:,:,1:]-b[:,:,:,:-1])).abs().mean()+(a[:,:,1:,:]-a[:,:,:-1,:]-(b[:,:,1:,:]-b[:,:,:-1,:])).abs().mean())
def im(z):
 with torch.inference_mode(): out=dec.decode(F.pixel_unshuffle(((z+1)/2).clamp(0,1),2));return Image.fromarray((out[0].permute(1,2,0).clamp(0,1)*255).round().to(torch.uint8).numpy(),'RGB')
@torch.inference_mode()
def sample(cl,seed):
 m.eval();l=labels[cl:cl+1];g=torch.Generator().manual_seed(seed);x=torch.randn((1,3,64,64),generator=g);ts=torch.linspace(999,0,32).round().long().tolist();frames=[im(x.clamp(-1,1))]
 for i,t in enumerate(ts):
  a=bar[t];prev=bar[ts[i+1]] if i+1<len(ts) else x.new_tensor(1);ti=torch.full((1,),t);u,c=m(torch.cat([x,x]),torch.cat([ti,ti]),torch.cat([torch.zeros_like(l),l])).chunk(2);x0=(u+2*(c-u)).clamp(-1,1);eps=(x-a.sqrt()*x0)/(1-a).sqrt().clamp(min=1e-8);x=prev.sqrt()*x0+(1-prev).sqrt()*eps
  assert torch.isfinite(x).all()
  if (i+1)%4==0:frames.append(im(x.clamp(-1,1)))
 m.train();return im(x.clamp(-1,1)),frames
start=time.monotonic();n=0
try:
 for i in range(steps):
  if t_total>=480 or time.monotonic()-start>=540:break
  # Deliberately cover high noise: 60% both images receive 650..999, remaining low/moderate.
  if i%5<2:t=torch.randint(650,1000,(2,),generator=g)
  elif i%5<4:t=torch.randint(250,650,(2,),generator=g)
  else:t=torch.randint(0,250,(2,),generator=g)
  a=bar[t,None,None,None];eps=torch.randn(target.shape,generator=g);noisy=a.sqrt()*target+(1-a).sqrt()*eps;ids=labels.clone();ids[torch.rand((2,),generator=g)<.10]=0;t0=time.perf_counter();optim.zero_grad(set_to_none=True);pred=m(noisy,t,ids);loss=F.l1_loss(pred,target)+.3*edge(pred,target);assert torch.isfinite(loss);loss.backward();gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);assert float(gn)>0;optim.step();t_total+=time.perf_counter()-t0;n=i+1;history.append(float(loss.detach()));
  if n==1 or n%50==0 or n==steps:say('STEP',n,'/',steps,'loss',round(float(np.mean(history[-50:])),5),'optimizer seconds',round(t_total,2))
except KeyboardInterrupt:
 torch.save({'weights':m.state_dict(),'step':n,'optimizer':optim.state_dict()},OUT/'interrupted-local.pt');raise SystemExit(130)
assert n>0;ck=OUT/'uria-rgb64-detail-candidate.pt';torch.save({'format':'synthesis-uria-rgb64-x0-detail-v1','parent_sha256':sha(parent),'denoiser':m.state_dict(),'params':P,'steps':n,'prompts':prompts,'decoder_sha256':sha(CP)},ck);say('Frozen model',sha(ck));m.eval();g2=torch.Generator().manual_seed(41005)
with torch.inference_mode():
 t=torch.full((2,),500);a=bar[t,None,None,None];noisy=a.sqrt()*target+(1-a).sqrt()*torch.randn(target.shape,generator=g2);pred=m(noisy,t,labels).clamp(-1,1);psnr=[float(-10*np.log10(max(float(F.mse_loss((pred[i]+1)/2,(target[i]+1)/2)),1e-12))) for i in range(2)]
say('Moderate noise diagnostic PSNR',psnr,'(known source input, not generation)');imgs=[];keys=[]
for s in (29501,29502,29503,29504):
 for cl in range(2):
  result,frames=sample(cl,s);i=len(imgs);result.save(OUT/f'actual-{s}-{cl}.png');imgs.append(result);keys.append({'idx':i,'seed':s,'class':['apple','cup'][cl]})
  if s==29501 and cl==0:
   can=Image.new('RGB',(5*148,2*156),(15,19,25));d=ImageDraw.Draw(can)
   for j,im0 in enumerate(frames):xx=j%5*148+10;yy=j//5*156+4;can.paste(im0,(xx,yy));d.text((xx,yy+130),f'{j*4} steps',fill='white')
   can.save(OUT/'real-denoise-sequence.png')
order=list(range(8));random.Random(9372).shuffle(order);sheet=Image.new('RGB',(4*148,2*156),(15,19,25));d=ImageDraw.Draw(sheet);k=[]
for j,i in enumerate(order):xx=j%4*148+10;yy=j//4*156+4;sheet.paste(imgs[i],(xx,yy));d.text((xx,yy+130),f'ID {j+1:02}',fill='white');k.append({'id':j+1,**keys[i]})
sheet.save(OUT/'blind-generation.png');(OUT/'blind-key-private.json').write_text(json.dumps(k));rep={'schema':'rgb64-x0-memorization-detail','parent_sha256':sha(parent),'parameters':P,'steps':n,'optimizer_seconds':t_total,'train_photos':2,'moderate_t500_psnr':psnr,'loss_history':history,'checkpoint_sha256':sha(ck),'blind_pairs':4,'gate':'both PSNR>20 dB and at least 3/4 paired both recognizable; not generalization'};(OUT/'raw-report-private.json').write_text(json.dumps(rep,indent=2));say('Finished 8 actual noise-origin generations. Blind gate pending.')

