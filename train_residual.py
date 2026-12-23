import sys,types,time,random,json,hashlib,pathlib,statistics,os
sys.modules.setdefault('resource', types.ModuleType('resource'))
import torch,numpy as np
from PIL import Image,ImageDraw
from uria_residual_model import UriaResidualAE
from native128_ae import objective,metrics,resize_baseline,to_png
R=pathlib.Path(__file__).parent; OUT=R/'runs'/'uria-residual-local-001'; OUT.mkdir(parents=True,exist_ok=False)
log=OUT/'training.log'
def say(*args):
 s=' '.join(map(str,args));print(s,flush=True)
 with log.open('a',encoding='utf-8') as f:f.write(s+'\n')
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
plan=json.loads((R/'private-data-plan.json').read_text(encoding='utf-8')); assert sha(R/'private-data-plan.json')=='9f5662a0741b378e5d041fd6768135e043ab397fe17928e05464edd332d5b423'
def load(name):
 a=[]
 for r in plan[name]:
  p=R/r['path']; assert sha(p)==r['sha256']; im=Image.open(p).convert('RGB');assert im.size==(128,128);a.append((r,torch.from_numpy(np.array(im,dtype=np.float32)).permute(2,0,1)/255))
 return a
train=load('train');dev=load('internal_dev');assert len(train)==51 and len(dev)==8
seed=320113;torch.manual_seed(seed);torch.set_num_threads(4);rng=random.Random(seed);m=UriaResidualAE();P=sum(x.numel() for x in m.parameters());optim=torch.optim.AdamW(m.parameters(),lr=3e-4,foreach=False)
initial=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in m.parameters())).hexdigest(); x=dev[0][1].unsqueeze(0)
with torch.no_grad(): y,z=m(x); assert z.shape[1:]==(12,32,32) and torch.equal(y,resize_baseline(x))
say('SYNTHESIS URIA / RESIDUAL AE / NATIVE 128x128 | CPU 4 threads');say('Training images:',len(train),'Internal validation:',len(dev),'Final locked evaluation: 16 groups');say('Own trainable parameters:',P,'Latent: 12x32x32 = 12,288 scalars, baseline exact at step 0.');say('Max 2700 steps, 10 minute safety limit. Ctrl+C to stop. No production changes.');say('Output:',OUT)
@torch.inference_mode()
def evaluate(pool,preview=None):
 m.eval();rows=[]; images=[]
 for r,x0 in pool:
  x=x0.unsqueeze(0);y,z=m(x);base=resize_baseline(x); rows.append({'id':r['id'],'group':r['group'],'learned':metrics(y,x),'baseline':metrics(base,x)})
  if preview: images.append((to_png(x),to_png(base),to_png(y)))
 if preview:
  W=3*156;H=34+len(images)*156; canvas=Image.new('RGB',(W,H),(15,19,25));d=ImageDraw.Draw(canvas)
  for i,t in enumerate(['INPUT 128','BASELINE','URIA RECONSTRUCTION']):d.text((i*156+4,10),t,fill=(230,235,240))
  for i,ims in enumerate(images):
   for j,im in enumerate(ims):canvas.paste(im,(j*156+14,34+i*156))
   d.text((5,34+i*156+130),f'{i+1:02}',fill=(220,220,220))
  canvas.save(preview)
 m.train();s={k:{q:float(np.mean([r[k][q] for r in rows])) for q in ('psnr','ssim','edge_mae','mae')} for k in ('learned','baseline')};return rows,s
start=time.monotonic();losses=[];snapshots=[];best=None;step=0
try:
 for i in range(2700):
  if time.monotonic()-start>600: break
  ix=[rng.randrange(len(train)) for _ in range(2)]; xs=[train[j][1].flip(2) if rng.random()<.5 else train[j][1] for j in ix];x=torch.stack(xs);optim.zero_grad(set_to_none=True);y,z=m(x);loss=objective(y,x);assert torch.isfinite(loss);loss.backward();gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);assert float(gn)>0;optim.step();step=i+1;losses.append(float(loss.detach()));
  if step==1 or step%100==0:say('STEP',step,'/2700','loss',round(float(np.mean(losses[-100:])),6),'elapsed',round(time.monotonic()-start,1),'sec')
  if step in (300,900,2700):
   _,s=evaluate(dev,OUT/f'preview-step-{step}.png');d=s['learned']['psnr']-s['baseline']['psnr'];q=s['learned']['ssim']-s['baseline']['ssim'];edge=s['learned']['edge_mae']/s['baseline']['edge_mae'];snapshots.append({'step':step,'loss_mean_last100':float(np.mean(losses[-100:])),'internal_dev':s,'psnr_delta':d,'ssim_delta':q,'edge_ratio':edge});say('DEV',step,'PSNR delta',round(d,3),'SSIM delta',round(q,4),'edge ratio',round(edge,4));ck=OUT/f'uria-residual-step-{step}.pt';torch.save({'format':'synthesis-uria-residual-ae-v1','weights':m.state_dict(),'parameters':P,'latent_shape':[12,32,32],'step':step,'initial_sha256':initial,'train_manifest_sha256':sha(R/'private-data-plan.json')},ck)
   preview=OUT/f'preview-step-{step}.png'; (OUT/'latest-preview.png').write_bytes(preview.read_bytes())
   score=(d,q,-edge); best=(score,ck,step) if best is None or score>best[0] else best
except KeyboardInterrupt:
 say('STOPPED BY USER');torch.save({'format':'synthesis-uria-residual-ae-v1','weights':m.state_dict(),'step':step,'parameters':P,'optimizer':optim.state_dict(),'rng_state':rng.getstate()},OUT/'interrupted-local-resume.pt');raise SystemExit(130)
if not best: say('No evaluation checkpoint reached.');raise SystemExit(2)
ck=torch.load(best[1],map_location='cpu',weights_only=True);m.load_state_dict(ck['weights']);candidate=OUT/'uria-residual-native128-candidate.pt';torch.save(ck,candidate);say('FROZEN CANDIDATE step',best[2], 'sha256',sha(candidate));say('Now evaluating the locked 16; this data was never used in training or selection.')
final=load('final_reserve');assert len(final)==16; rows,s=evaluate(final,OUT/'final-reconstruction-comparison.png');deltas=[r['learned']['psnr']-r['baseline']['psnr'] for r in rows];ss=[r['learned']['ssim']-r['baseline']['ssim'] for r in rows];dp=s['learned']['psnr']-s['baseline']['psnr'];ds=s['learned']['ssim']-s['baseline']['ssim'];er=s['learned']['edge_mae']/s['baseline']['edge_mae'];both=sum(d>=0 and q>=0 for d,q in zip(deltas,ss));gate=dp>=.5 and ds>=.02 and statistics.median(deltas)>0 and both>=12 and er<=1.0;report={'schema':'synthesis-uria-residual-ae-local-v1','parameters':P,'steps':step,'selected_step':best[2],'optimizer_and_eval_wall_seconds':time.monotonic()-start,'training_count':51,'internal_dev_count':8,'heldout_count':16,'snapshots':snapshots,'final_summary':s,'psnr_delta':dp,'ssim_delta':ds,'edge_ratio':er,'median_psnr_delta':statistics.median(deltas),'both_psnr_ssim_nonworse':both,'numeric_gate_passed':gate,'checkpoint_sha256':sha(candidate),'limitation':'Reconstruction only; not text-to-image or photo generation. Blind evaluation pending.'}
(OUT/'private-final-report.json').write_text(json.dumps({'report':report,'rows':rows},indent=2),encoding='utf-8');(OUT/'public-aggregate-report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');(OUT/'loss-history.json').write_text(json.dumps({'loss':losses}),encoding='utf-8');say('FINAL',json.dumps({'selected_step':best[2],'psnr_delta':dp,'ssim_delta':ds,'edge_ratio':er,'both':both,'numeric_pass':gate}));say('Actual comparison:',OUT/'final-reconstruction-comparison.png');say('Done. This is reconstruction, not image generation.')
