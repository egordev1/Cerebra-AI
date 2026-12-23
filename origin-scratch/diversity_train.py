"""Dataset-only expanded B against immutable archived A. Local draft, no automatic fetch."""
import argparse,pathlib,json,random,time,torch,numpy as np
from PIL import Image,ImageDraw
from torch.nn import functional as F
import diversity_core as f
import scratch_core as c
import runner_io as rio
OLD_A='a684759ca4b77cbcce4a4177666b30dcf1da07104d154c4c4682c30793360863'
OLD_REPORT='03f70b54d4a17c8e0f5a7fe8883ec57d98a0e2ec7e6b147cf5d65c47da33c7a2'
INPUT_DIGEST='c96cc974a5e74582d289d40f2de70be5803ce362f5c96acca74e094de793ab85'
INITIAL='e04c39843b4dffd8b721ab1274101814029057d1ffcb54b2a0fe5e4d4ee917b9'
DECODER='359e285e680318ed7d084399f36cf7afb90593bfc013e6998e72d1f36bbaed12'
MANIFEST='8f52d51ad1462a5de10823d2b0abf286afa1a6499a0868b7044ebf0e9a071db4'
PILOT=tuple(range(31101,31109));FINAL=tuple(range(31121,31129))
SCHEDULE_DIGEST='39c82c04c0bd7a98400e839138ccacca1bb07836cbcf797b44e8a47f788d2c85'
def main():
 p=argparse.ArgumentParser()
 for k in ('manifest','manifest-sha','old-manifest','data','decoder','old-a','old-report','out'):p.add_argument('--'+k,required=True)
 z=p.parse_args();root=pathlib.Path(z.data);assert not set(PILOT)&set(FINAL)
 assert torch.__version__.startswith('2.4.1')  # exact original GitHub runtime
 assert c.sha(pathlib.Path(z.manifest))==z.manifest_sha and c.sha(pathlib.Path(z.old_manifest))==MANIFEST and c.sha(pathlib.Path(z.old_a))==OLD_A and c.sha(pathlib.Path(z.old_report))==OLD_REPORT
 m=json.load(open(z.manifest));rio.validate_public(m);rows=m['rows'];classes=tuple(m['classes']);assert classes==('chair','lamp')
 old_rows=json.load(open(z.old_manifest))['rows'];f.validate_expansion(old_rows,rows,m['private_final_gate'])
 report=json.load(open(z.old_report));hashes=f.verify_control(report,INITIAL,OLD_A,INPUT_DIGEST,DECODER)
 for r in rows:assert c.sha(c.valid_path(root,r['id']+'.png'))==r['normalized_sha256']
 torch.set_num_threads(4);torch.use_deterministic_algorithms(True);a,b=c.matched_models(421);assert c.tensor_hash(a)==c.tensor_hash(b)==INITIAL
 ck=torch.load(z.old_a,map_location='cpu',weights_only=True);assert ck['arm']=='A' and ck['steps']==600 and ck['initial_hash']==INITIAL and tuple(ck['classes'])==classes and ck['decoder_sha256']==DECODER
 a.load_state_dict(ck['denoiser'],strict=True);a.eval().requires_grad_(False);a_state=c.tensor_hash(a)
 assert c.sha(pathlib.Path(z.decoder))==DECODER;decoder=c.freeze_decoder(c.UriaResidualAE());decoder.load_state_dict(torch.load(z.decoder,map_location='cpu',weights_only=True)['weights'],strict=True);decoder_state=c.tensor_hash(decoder);assert decoder_state==report['checkpoint']['frozen_decoder_tensor_hash']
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
 # Validate ALL input hashes before any optimization. Recheck each before update.
 for i in range(600):assert f.prepare(old_pool,labels,c.plan_step(i,8181,12,8))['sha']==hashes[i],'archived old input mismatch'
 assert f.full_old_schedule_digest()==SCHEDULE_DIGEST
 for i in range(600):f.assert_schedule(i,f.new_plan(i,24,24))
 print('ORIGIN_DIVERSITY_PROVENANCE_PASS',INITIAL,600,SCHEDULE_DIGEST,flush=True)
 opt=torch.optim.AdamW(b.parameters(),lr=3e-4,foreach=False);out=pathlib.Path(z.out);out.mkdir(exist_ok=False);history=[];start=time.monotonic();n=0
 for i in range(600):
  if time.monotonic()-start>=240:break
  q=f.new_plan(i,24,24);v=c.update(b,opt,pool,labels,q,'A');v['schedule_sha256']=f.assert_schedule(i,q);v['old_input_equal']=v['input_sha256']==hashes[i];history.append(v);n=i+1
  if n==1 or n%100==0:print('ORIGIN_DIVERSITY_STEP',n,'loss',v['loss'],'gradient',v['grad_norm'],'schedule_sha',v['schedule_sha256'],flush=True)
 assert n>0 and c.tensor_hash(a)==a_state and c.tensor_hash(decoder)==decoder_state
 new=out/'B-expanded-frozen.pt';torch.save(dict(denoiser=b.state_dict(),initial_hash=INITIAL,steps=n,arm='B',classes=classes,decoder_sha256=DECODER,control_sha256=OLD_A,objective='plain MAE; expanded dataset only'),new)
 reloaded=c.RGB64Uria();reloaded.load_state_dict(torch.load(new,map_location='cpu',weights_only=True)['denoiser'],strict=True);assert c.tensor_hash(reloaded)==c.tensor_hash(b)
 rep=dict(steps_new=n,optimizer_seconds_new=sum(x['optimizer_seconds'] for x in history),archived_A_optimizer_seconds=report['training']['optimizer_seconds_A'],training_wall_seconds=time.monotonic()-start,initial_hash=INITIAL,verified_input_count=600,control_input_ordered_digest=INPUT_DIGEST,control_sha256=OLD_A,b_sha256=c.sha(new),decoder_state=decoder_state,schedule_digest=SCHEDULE_DIGEST,old_input_equal_count=sum(x['old_input_equal'] for x in history),new_manifest_sha256=z.manifest_sha,logs=history)
 (out/'diversity-report.json').write_text(json.dumps(rep,indent=2));print('ORIGIN_DIVERSITY_TRAIN_FINAL',n,rep['optimizer_seconds_new'],flush=True)
 if n!=600:return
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
     d={name:float(F.l1_loss(model(noisy,t,label),x)) for name,model in [('A',a),('B',b)]}
     d.update(blank=float(F.l1_loss(torch.ones_like(x),x)),mean=float(F.l1_loss(mus,x)),median=float(F.l1_loss(med,x)));results.append(dict(cls=cl,t=tv,metrics=d))
  return results
 rep['dev_known_noise']=dev_eval()
 imgs=[];key=[];train_pixels=[np.array(Image.open(root/(r['id']+'.png')).convert('RGB'),dtype=np.int16) for r in rows if r['split']=='train']
 for arm,model in [('A',a),('B',b)]:
  for seed in PILOT:
   for cl in classes:
    x=c.sample(model,decoder,cl,seed);arr=(x[0].permute(1,2,0).clamp(0,1)*255).round().to(torch.uint8).numpy();im=Image.fromarray(arr,'RGB');fn=f'{arm}-{seed}-{cl}.png';im.save(out/fn);imgs.append(im)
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
 canvas=Image.new('RGB',(800,480),'#151d25');d=ImageDraw.Draw(canvas);d.text((20,15),'Expanded B plain MAE, 100-step mean; archived A endpoints only',fill='white')
 curves=[[sum(x['plain_mae'] for x in history[i:i+100])/len(history[i:i+100]) for i in range(0,len(history),100)]];hi=max(max(curves[0]),report['training']['first_A_plain_mae'])*1.1
 for v,col in zip(curves,('#e6b3ff',)):
  pts=[(55+(i+1)*700/6,420-x/hi*350) for i,x in enumerate(v)];d.line(pts,fill=col,width=3)
  for x,y in pts:d.ellipse((x-3,y-3,x+3,y+3),fill=col)
 d.text((20,450),'B purple: actual means. A archived first/last single steps %.4f / %.4f' % (report['training']['first_A_plain_mae'],report['training']['last_A_plain_mae']),fill='white');canvas.save(out/'actual-curves.png')
 print('ORIGIN_DIVERSITY_FINAL',json.dumps({k:v for k,v in rep.items() if k not in ('logs','dev_known_noise')}),flush=True)
if __name__=='__main__':main()
