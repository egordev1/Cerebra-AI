"""Draft paired optimization core: no automatic data fetching, no release, no public final audit."""
import argparse,json,pathlib,time,torch,numpy as np
from PIL import Image
from torch.nn import functional as F
import scratch_core as c
import runner_io as rio
import random
from PIL import ImageDraw
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--manifest',required=True);p.add_argument('--data',required=True);p.add_argument('--decoder',required=True);p.add_argument('--out',required=True)
 p.add_argument('--expected-sha',required=True);p.add_argument('--steps',type=int,default=600,choices=[600])
 a=p.parse_args();root=pathlib.Path(a.data);assert c.sha(pathlib.Path(a.manifest))==a.expected_sha;m=json.load(open(a.manifest));rio.validate_public(m);rows=m['rows'];classes=tuple(m['classes'])
 for r in rows:
  pth=c.valid_path(root,r['id']+'.png');assert c.sha(pth)==r['normalized_sha256']
 # This draft assumes private full split registry. Only train rows enter updates; no final evaluation here.
 torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.manual_seed(421)
 model_a,model_b=c.matched_models(421);initial=c.tensor_hash(model_a)
 decoder_path=pathlib.Path(a.decoder)
 assert c.sha(decoder_path)=='359e285e680318ed7d084399f36cf7afb90593bfc013e6998e72d1f36bbaed12'
 decoder=c.freeze_decoder(c.UriaResidualAE());decoder.load_state_dict(torch.load(decoder_path,map_location='cpu',weights_only=True)['weights'],strict=True);frozen=c.tensor_hash(decoder)
 pool=[]
 for cl in classes:
  images=[]
  for r in sorted([r for r in rows if r['split']=='train' and r['category']==cl],key=lambda r:r['id']):
   x=torch.from_numpy(np.array(Image.open(root/(r['id']+'.png')),dtype=np.float32)).permute(2,0,1)/255;images.append(x)
  pool.append(F.interpolate(torch.stack(images),size=64,mode='bilinear',align_corners=False,antialias=True)*2-1)
 labels=torch.stack([c.tokenize(cl) for cl in classes]);opts=[torch.optim.AdamW(m.parameters(),lr=3e-4,foreach=False) for m in (model_a,model_b)]
 out=pathlib.Path(a.out);out.mkdir(exist_ok=False);logs=[[],[]];start=time.monotonic();n=0
 for n0 in range(a.steps):
  if time.monotonic()-start>=480:break
  q=c.plan_step(n0,8181,len(pool[0]),len(pool[1]))
  ra=c.update(model_a,opts[0],pool,labels,q,'A');rb=c.update(model_b,opts[1],pool,labels,q,'B');assert ra['input_sha256']==rb['input_sha256']
  logs[0].append(ra);logs[1].append(rb);n=n0+1
  if n==1 or n%100==0:print('PAIRED_STEP',n,'A',ra['plain_mae'],'B',rb['plain_mae'],flush=True)
 assert n>0 and c.tensor_hash(decoder)==frozen
 for arm,model in zip(('A','B'),(model_a,model_b)):
  f=out/f'{arm}-frozen.pt';torch.save(dict(denoiser=model.state_dict(),initial_hash=initial,steps=n,arm=arm,classes=classes,decoder_sha256=c.sha(decoder_path)),f)
  load=c.RGB64Uria();load.load_state_dict(torch.load(f,map_location='cpu',weights_only=True)['denoiser'],strict=True);assert c.tensor_hash(load)==c.tensor_hash(model)
 report=dict(steps_per_arm=n,initial_hash=initial,frozen_decoder_hash=frozen,optimizer_seconds=[sum(x['optimizer_seconds'] for x in z) for z in logs],wall_seconds=time.monotonic()-start,complete_fixed600=n==600,logs=logs)
 (out/'paired-report.json').write_text(json.dumps(report,indent=2));print('PAIRED_TRAIN_FINAL',n,report['optimizer_seconds'],flush=True)
 # Freeze first. No DEV selection, no extension, no source final rows.
 if n!=600:print('PARTIAL_ONLY: no eval or promotion',flush=True);return
 @torch.inference_mode()
 def dev_eval(model):
  vals={}
  model.eval()
  for cl in classes:
   lab=c.tokenize(cl)[None];loss=[]
   for r in sorted([r for r in rows if r['split']=='dev' and r['category']==cl],key=lambda r:r['id']):
    x=torch.from_numpy(np.array(Image.open(root/(r['id']+'.png')),dtype=np.float32)).permute(2,0,1)[None]/255
    x=F.interpolate(x,size=64,mode='bilinear',align_corners=False,antialias=True)*2-1
    for tval in (500,850):
     t=torch.tensor([tval]);bar=c.schedule();av=bar[t,None,None,None];eps=torch.randn(x.shape,generator=torch.Generator().manual_seed(88123+tval));pred=model(av.sqrt()*x+(1-av).sqrt()*eps,t,lab);assert torch.isfinite(pred).all();loss.append(float(F.l1_loss(pred,x)))
   vals[cl]=sum(loss)/len(loss)
  return vals
 report['dev_known_noise_mae']={arm:dev_eval(model) for arm,model in zip(('A','B'),(model_a,model_b))}
 # New independent inference seeds; no original photos fed to sample.
 imgs=[];key=[];seeds=list(range(30961,30969))
 train_pixels=[np.array(Image.open(root/(r['id']+'.png')).convert('RGB'),dtype=np.int16) for r in rows if r['split']=='train']
 for arm,model in zip(('A','B'),(model_a,model_b)):
  for seed in seeds:
   for cl in classes:
    x=c.sample(model,decoder,cl,seed);assert torch.isfinite(x).all()
    arr=(x[0].permute(1,2,0).clamp(0,1)*255).round().to(torch.uint8).numpy()
    im=Image.fromarray(arr,'RGB');fn=f'{arm}-{seed}-{cl}.png';im.save(out/fn);imgs.append(im);nearest=min(float(np.abs(arr.astype(np.int16)-v).mean()) for v in train_pixels);key.append(dict(arm=arm,seed=seed,cls=cl,file=fn,sha256=c.sha(out/fn),nearest_train_rgb128_mae=nearest,exact_train_rgb128_copy=nearest==0.0))
 order=list(range(32));random.Random(88231).shuffle(order);blind=[]
 for j in range(0,32,8):
  sheet=Image.new('RGB',(4*148,2*156),'#131922');d=ImageDraw.Draw(sheet)
  for h,idx in enumerate(order[j:j+8]):
   x=h%4*148+10;y=h//4*156+4;sheet.paste(imgs[idx],(x,y));d.text((x,y+130),f'ID {j+h+1:02}',fill='white');blind.append(dict(id=j+h+1,**key[idx]))
  sheet.save(out/f'blind-generation-{j//8+1}.png')
 (out/'blind-key.json').write_text(json.dumps(blind))
 report['generated_seeds']=seeds;report['generated_count']=len(imgs);report['exact_train_rgb128_copy_count']=sum(x['exact_train_rgb128_copy'] for x in key);report['checkpoint_sha256']={arm:c.sha(out/f'{arm}-frozen.pt') for arm in ('A','B')};report['decoder_unchanged']=c.tensor_hash(decoder)==frozen
 (out/'paired-report.json').write_text(json.dumps(report,indent=2))
 credits=[{k:r[k] for k in ('source_url','license','license_url','credit','crop_box','split')} for r in rows]
 (out/'public-attribution.json').write_text(json.dumps(dict(sources=credits,modification='Full EXIF-corrected RGB frame contain at max114x114 Lanczos, center on white 128x128; train uses downsampled 64 RGB.'),indent=2))
 # Actual plain MAE, comparable across two distinct objectives.
 im=Image.new('RGB',(800,480),'#151d25');d=ImageDraw.Draw(im);d.text((20,15),'Paired RGB64 plain MAE, mean each 100 steps',fill='white')
 curves=[[sum(x['plain_mae'] for x in z[i:i+100])/len(z[i:i+100]) for i in range(0,len(z),100)] for z in logs];hi=max(max(v) for v in curves)*1.1
 for v,col in zip(curves,('#69e7bb','#e6b3ff')):
  pts=[(55+(i+1)*700/6,420-x/hi*350) for i,x in enumerate(v)];d.line(pts,fill=col,width=3)
  for x,y in pts:d.ellipse((x-3,y-3,x+3,y+3),fill=col)
 d.text((20,450),'A green; B purple. Not proof of recognizable generation.',fill='white');im.save(out/'actual-curves.png')
 print('ORIGIN_MATCHED_FINAL',json.dumps({k:v for k,v in report.items() if k!='logs'}),flush=True)
if __name__=='__main__':main()
