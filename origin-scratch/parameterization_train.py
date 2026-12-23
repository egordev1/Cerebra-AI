"""Fresh matched x0 versus velocity prediction, same linear head and MSE."""
import argparse,pathlib,json,random,time,torch,numpy as np
from PIL import Image,ImageDraw
from torch.nn import functional as F
import diversity_core as f
import parameterization_core as pc
import scratch_core as c
import runner_io as rio
INITIAL='e04c39843b4dffd8b721ab1274101814029057d1ffcb54b2a0fe5e4d4ee917b9'
DECODER='359e285e680318ed7d084399f36cf7afb90593bfc013e6998e72d1f36bbaed12'
MANIFEST='8f52d51ad1462a5de10823d2b0abf286afa1a6499a0868b7044ebf0e9a071db4'
PILOT=tuple(range(31301,31309));FINAL=tuple(range(31321,31329))
SCHEDULE_DIGEST='39c82c04c0bd7a98400e839138ccacca1bb07836cbcf797b44e8a47f788d2c85'
def main():
 p=argparse.ArgumentParser()
 for k in ('manifest','manifest-sha','old-manifest','data','decoder','out'):p.add_argument('--'+k,required=True)
 z=p.parse_args();root=pathlib.Path(z.data);assert not set(PILOT)&set(FINAL)
 assert torch.__version__.startswith('2.4.1')  # exact original GitHub runtime
 assert c.sha(pathlib.Path(z.manifest))==z.manifest_sha and c.sha(pathlib.Path(z.old_manifest))==MANIFEST
 m=json.load(open(z.manifest));rio.validate_public(m);rows=m['rows'];classes=tuple(m['classes']);assert classes==('chair','lamp')
 old_rows=json.load(open(z.old_manifest))['rows'];f.validate_expansion(old_rows,rows,m['private_final_gate'])
 for r in rows:assert c.sha(c.valid_path(root,r['id']+'.png'))==r['normalized_sha256']
 torch.set_num_threads(4);torch.use_deterministic_algorithms(True);a,b=pc.models(421);assert c.tensor_hash(a)==c.tensor_hash(b)==INITIAL
 assert c.sha(pathlib.Path(z.decoder))==DECODER;decoder=c.freeze_decoder(c.UriaResidualAE());decoder.load_state_dict(torch.load(z.decoder,map_location='cpu',weights_only=True)['weights'],strict=True);decoder_state=c.tensor_hash(decoder)
 def load(r):
  x=torch.from_numpy(np.array(Image.open(root/(r['id']+'.png')),dtype=np.float32)).permute(2,0,1)/255;return F.interpolate(x[None],size=64,mode='bilinear',align_corners=False,antialias=True)[0]*2-1
 # Use exactly original batched interpolation for training pool, not per-image load.
 def build_pool(rr):
  pool=[]
  for cl in classes:
   images=[]
   for r in sorted([q for q in rr if q['split']=='train' and q['category']==cl],key=lambda q:q['id']):
    images.append(torch.from_numpy(np.array(Image.open(root/(r['id']+'.png')),dtype=np.float32)).permute(2,0,1)/255)
   pool.append(F.interpolate(torch.stack(images),size=64,mode='bilinear',align_corners=False,antialias=True)*2-1)
  return pool
 old_pool=build_pool(old_rows);pool=build_pool(rows);assert [len(x) for x in old_pool]==[12,8] and [len(x) for x in pool]==[24,24]
 labels=torch.stack([c.tokenize(cl) for cl in classes])
 # Exact schedule and shared inputs for both; each arm sees same expanded train pool.
 assert f.full_old_schedule_digest()==SCHEDULE_DIGEST
 expected=[]
 for i in range(600):
  q=f.new_plan(i,24,24);z0=pc.prepare(pool,labels,q)
  assert z0['input_hash']==pc.prepare(pool,labels,q)['input_hash']
  expected.append((z0['input_hash'],pc.sha(z0['target_A']),pc.sha(z0['target_B']),f.schedule_sha(q)))
 print('ORIGIN_PARAM_PROVENANCE_PASS',INITIAL,600,SCHEDULE_DIGEST,flush=True)
 opts=[torch.optim.AdamW(x.parameters(),lr=3e-4,foreach=False) for x in (a,b)]
 out=pathlib.Path(z.out);out.mkdir(exist_ok=False);history=[];start=time.monotonic();n=0
 for i in range(600):
  if time.monotonic()-start>=420:break
  q=f.new_plan(i,24,24);z0=pc.prepare(pool,labels,q)
  assert (z0['input_hash'],pc.sha(z0['target_A']),pc.sha(z0['target_B']),f.schedule_sha(q))==expected[i]
  aa=pc.update(a,opts[0],z0,'A');bb=pc.update(b,opts[1],z0,'B')
  assert aa['input_sha256']==bb['input_sha256']==z0['input_hash']
  history.append(dict(A=aa,B=bb,schedule_sha256=f.schedule_sha(q)));n=i+1
  if n==1 or n%100==0:print('ORIGIN_PARAM_STEP',n,'A x0 MAE',aa['x0_mae'],aa['grad_norm'],'B x0 MAE',bb['x0_mae'],bb['grad_norm'],flush=True)
 assert c.tensor_hash(decoder)==decoder_state
 checkpoints={}
 for arm,model in [('A',a),('B',b)]:
  path=out/f'{arm}-frozen.pt';torch.save(dict(denoiser=model.state_dict(),initial_hash=INITIAL,steps=n,arm=arm,classes=classes,decoder_sha256=DECODER,objective='MSE',parameterization='x0' if arm=='A' else 'v',head='linear'),path)
  reloaded=pc.LinearRGB64();reloaded.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['denoiser'],strict=True);assert c.tensor_hash(reloaded)==c.tensor_hash(model)
  checkpoints[arm]=c.sha(path)
 rep=dict(steps_per_arm=n,aggregate_updates=2*n,optimizer_seconds={arm:sum(x[arm]['optimizer_seconds'] for x in history) for arm in ('A','B')},training_wall_seconds=time.monotonic()-start,initial_hash=INITIAL,checkpoint_sha256=checkpoints,decoder_state=decoder_state,schedule_digest=SCHEDULE_DIGEST,shared_input_verified=n,repeat_preflight_verified=600,new_manifest_sha256=z.manifest_sha,logs=history)
 (out/'diversity-report.json').write_text(json.dumps(rep,indent=2));print('ORIGIN_PARAM_TRAIN_FINAL',n,rep['optimizer_seconds'],flush=True)
 if n!=600:raise RuntimeError('partial matched pilot; no evaluation')
 a.eval().requires_grad_(False);b.eval().requires_grad_(False)
 # Class-conditional blank/mean/pixelwise median baselines; known DEV inputs only.
 @torch.inference_mode()
 def dev_eval():
  results=[]
  for ci,cl in enumerate(classes):
   mus=pool[ci].mean(0,keepdim=True);med=pool[ci].median(0).values[None];label=labels[ci:ci+1]
   for r in sorted([q for q in rows if q['split']=='dev' and q['category']==cl],key=lambda q:q['id']):
    x=load(r)[None]
    for tv in (500,850):
     t=torch.tensor([tv]);av=c.schedule()[t,None,None,None];eps=torch.randn(x.shape,generator=torch.Generator().manual_seed(88123+tv));noisy=av.sqrt()*x+(1-av).sqrt()*eps
     d={}
     mask=((x+1)/2).amin(1,keepdim=True)<.90
     for name,model in [('A',a),('B',b)]:
      for mode,cond in [('cond',label),('uncond',torch.zeros_like(label))]:
       pred=pc.to_x0(noisy,model(noisy,t,cond),av,name).clamp(-1,1);err=(pred-x).abs()
       d[name+'_'+mode+'_mae']=float(err.mean())
       for zone,m0 in [('fg',mask),('bg',~mask)]:
        m1=m0.expand_as(err);d[name+'_'+mode+'_'+zone+'_mae']=float(err[m1].mean()) if m1.any() else None
     d.update(blank=float(F.l1_loss(torch.ones_like(x),x)),expanded_pool_mean=float(F.l1_loss(mus,x)),expanded_pool_median=float(F.l1_loss(med,x)));results.append(dict(cls=cl,t=tv,metrics=d))
  return results
 rep['dev_known_noise']=dev_eval()
 imgs=[];key=[];train_pixels=[np.array(Image.open(root/(r['id']+'.png')).convert('RGB'),dtype=np.int16) for r in rows if r['split']=='train']
 for arm,model in [('A',a),('B',b)]:
  for seed in PILOT:
   for cl in classes:
    x=pc.sample(model,decoder,cl,seed,arm);assert torch.isfinite(x).all();arr=(x[0].permute(1,2,0).clamp(0,1)*255).round().to(torch.uint8).numpy();im=Image.fromarray(arr,'RGB');fn=f'{arm}-{seed}-{cl}.png';im.save(out/fn);imgs.append(im)
    nearest=min(float(np.abs(arr.astype(np.int16)-v).mean()) for v in train_pixels);rgb01=arr.astype(np.float32)/255;fg=float((rgb01.min(2)<.90).mean());white=float((rgb01.min(2)>.98).mean());key.append(dict(arm=arm,seed=seed,cls=cl,file=fn,sha256=c.sha(out/fn),nearest_train_rgb128_mae=nearest,exact_train_rgb128_copy=nearest==0,foreground_min_rgb01_lt_090=fg,white_min_rgb01_gt_098=white))
 order=list(range(32));random.Random(88331).shuffle(order);blind=[]
 for j in range(0,32,8):
  sheet=Image.new('RGB',(4*148,2*156),'#131922');d=ImageDraw.Draw(sheet)
  for h,idx in enumerate(order[j:j+8]):
   x=h%4*148+10;y=h//4*156+4;sheet.paste(imgs[idx],(x,y));d.text((x,y+130),f'ID {j+h+1:02}',fill='white');blind.append(dict(id=j+h+1,**key[idx]))
  sheet.save(out/f'blind-generation-{j//8+1}.png')
 (out/'blind-key.json').write_text(json.dumps(blind))
 rep['generated_seeds']=list(PILOT);rep['held_final_seeds_not_run']=list(FINAL);rep['exact_train_rgb128_copy_count']=sum(x['exact_train_rgb128_copy'] for x in key)
 (out/'diversity-report.json').write_text(json.dumps(rep,indent=2))
 credits=[{k:r[k] for k in ('source_url','license','license_url','credit','crop_box','split')} for r in rows];(out/'public-attribution.json').write_text(json.dumps(dict(sources=credits,modification='Full EXIF-corrected RGB frame contain at max114x114 Lanczos, center on white 128x128; train uses downsampled 64 RGB.'),indent=2))
 canvas=Image.new('RGB',(800,480),'#151d25');d=ImageDraw.Draw(canvas);d.text((20,15),'Comparable clipped-x0 MAE, actual 100-step means',fill='white')
 curves=[[sum(x[arm]['x0_mae'] for x in history[i:i+100])/len(history[i:i+100]) for i in range(0,len(history),100)] for arm in ('A','B')];hi=max(max(v) for v in curves)*1.1
 for v,col in zip(curves,('#66d9ef','#e6b3ff')):
  pts=[(55+(i+1)*700/6,420-x/hi*350) for i,x in enumerate(v)];d.line(pts,fill=col,width=3)
  for x,y in pts:d.ellipse((x-3,y-3,x+3,y+3),fill=col)
 d.text((20,450),'A cyan x0; B purple velocity; same 48 sources',fill='white');canvas.save(out/'actual-curves.png')
 print('ORIGIN_PARAM_FINAL',json.dumps({k:v for k,v in rep.items() if k not in ('logs','dev_known_noise')}),flush=True)
if __name__=='__main__':main()
