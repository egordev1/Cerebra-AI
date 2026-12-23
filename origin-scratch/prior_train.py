"""Stage2 conditional code prior; frozen verified codec; no source in sample."""
import argparse,pathlib,json,random,time,math,torch,numpy as np
from PIL import Image,ImageDraw
from torch.nn import functional as F
import prior_core as p
import vq_core as v
import scratch_core as c
import runner_io as rio
import diversity_core as f
MANIFEST='18610771e55115106f583bbdc5930e5de60f945da22f403bb71d95574e4ea94c'
OLD='8f52d51ad1462a5de10823d2b0abf286afa1a6499a0868b7044ebf0e9a071db4'
DECODER='359e285e680318ed7d084399f36cf7afb90593bfc013e6998e72d1f36bbaed12'
CODEC='0b15193de9b4197d8a6fc98e133ff09ade846cab5a739452f0f2cc9a9b65c6ab'
PILOT=tuple(range(31401,31409));HELD=tuple(range(31421,31429))
def dhash(img):
 x=np.asarray(img.convert('L').resize((9,8),Image.Resampling.LANCZOS));return (x[:,1:]>x[:,:-1]).reshape(-1)
def main():
 ap=argparse.ArgumentParser()
 for k in ('manifest','old-manifest','data','decoder','codec','out'):ap.add_argument('--'+k,required=True)
 z=ap.parse_args();assert torch.__version__.startswith('2.4.1') and not set(PILOT)&set(HELD)
 for path,sha in ((z.manifest,MANIFEST),(z.old_manifest,OLD),(z.decoder,DECODER),(z.codec,CODEC)):assert c.sha(pathlib.Path(path))==sha
 m=json.load(open(z.manifest));rio.validate_public(m);rows=m['rows'];f.validate_expansion(json.load(open(z.old_manifest))['rows'],rows,m['private_final_gate'])
 root=pathlib.Path(z.data);classes=('chair','lamp');assert tuple(m['classes'])==classes
 for r in rows:assert c.sha(c.valid_path(root,r['id']+'.png'))==r['normalized_sha256']
 torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
 codec=v.model(421);ck=torch.load(z.codec,weights_only=True,map_location='cpu');assert ck['steps']==800 and ck['grid']==[16,16] and ck['K']==64 and ck['D']==16 and ck['bits']==1536 and ck['decoder_sha256']==DECODER
 codec.load_state_dict(ck['weights'],strict=True);codec.eval().requires_grad_(False);codec_hash=c.tensor_hash(codec)
 decoder=c.freeze_decoder(c.UriaResidualAE());decoder.load_state_dict(torch.load(z.decoder,weights_only=True,map_location='cpu')['weights'],strict=True);dec_hash=c.tensor_hash(decoder)
 def load(r):
  x=np.array(Image.open(root/(r['id']+'.png')).convert('RGB'),dtype=np.float32);return torch.from_numpy(x).permute(2,0,1)/255
 def group(cl,split):return sorted([r for r in rows if r['category']==cl and r['split']==split],key=lambda r:r['id'])
 @torch.inference_mode()
 def encode(x):
  lo=F.interpolate(x,size=64,mode='bilinear',align_corners=False,antialias=True);ids=v.nearest(codec.encoder(lo),codec.codebook.weight).reshape(len(x),256);assert ((ids>=0)&(ids<64)).all();return ids
 train_rows=[group(cl,'train') for cl in classes];assert [len(x) for x in train_rows]==[24,24]
 train=torch.stack([encode(torch.stack([load(r) for r in rr])) for rr in train_rows]).clone()
 # Only TRAIN encoded here; no DEV or locked audit loaded or encoded before freeze.
 pos,uni=p.baselines(train);model=p.model(421);initial=c.tensor_hash(model);opt=torch.optim.AdamW(model.parameters(),lr=3e-4,foreach=False)
 out=pathlib.Path(z.out);out.mkdir(exist_ok=False);logs=[];start=time.monotonic();labels=torch.tensor([0,0,1,1])
 print('ORIGIN_PRIOR_PREFLIGHT_PASS',sum(x.numel() for x in model.parameters()),initial,codec_hash,dec_hash,flush=True)
 for n in range(1000):
  if time.monotonic()-start>=420:break
  a,b=p.batch(n,24,24);x=torch.stack([train[0,i] for i in a]+[train[1,i] for i in b]);seq,t=p.teacher(x,labels)
  st=time.perf_counter();opt.zero_grad(set_to_none=True);pred=model(seq)[:,1:];loss=F.cross_entropy(pred.reshape(-1,64),t.reshape(-1));assert torch.isfinite(loss);loss.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);assert float(gn)>0;opt.step()
  logs.append(dict(nll=float(loss.detach()),grad_norm=float(gn),optimizer_seconds=time.perf_counter()-st))
  if n==0 or (n+1)%100==0:print('ORIGIN_PRIOR_STEP',n+1,logs[-1],flush=True)
 assert c.tensor_hash(codec)==codec_hash and c.tensor_hash(decoder)==dec_hash
 path=out/'prior-frozen.pt';torch.save(dict(weights=model.state_dict(),steps=len(logs),initial_hash=initial,codec_sha256=CODEC,decoder_sha256=DECODER,classes=classes,grid=[16,16],K=64,width=p.W,layers=p.LAYERS,heads=p.HEADS),path)
 re=p.model(421);re.load_state_dict(torch.load(path,weights_only=True,map_location='cpu')['weights'],strict=True);assert c.tensor_hash(re)==c.tensor_hash(model);model.eval().requires_grad_(False)
 rep=dict(steps=len(logs),optimizer_seconds=sum(x['optimizer_seconds'] for x in logs),training_wall_seconds=time.monotonic()-start,parameters=sum(x.numel() for x in model.parameters()),initial_hash=initial,checkpoint_sha256=c.sha(path),codec_tensor_hash=codec_hash,decoder_tensor_hash=dec_hash,logs=logs)
 (out/'prior-report.json').write_text(json.dumps(rep,indent=2));print('ORIGIN_PRIOR_TRAIN_FINAL',rep['steps'],rep['optimizer_seconds'],flush=True)
 if len(logs)!=1000:raise RuntimeError('partial prior, no generation')
 @torch.inference_mode()
 def dev_eval():
  stats=[]
  for i,cl in enumerate(classes):
   rr=group(cl,'dev');assert len(rr)==8;codes=encode(torch.stack([load(r) for r in rr]));seq,t=p.teacher(codes,torch.full((len(codes),),i))
   nll=float(F.cross_entropy(model(seq)[:,1:].reshape(-1,64),t.reshape(-1)));pn=float(p.baseline_nll(pos,codes,i));un=float(-uni[i][codes].log().mean())
   stats.append(dict(cl=cl,nll=nll,perplexity=math.exp(nll),position_baseline_nll=pn,position_baseline_perplexity=math.exp(pn),unigram_baseline_nll=un,unigram_baseline_perplexity=math.exp(un)))
  return stats
 rep['dev_teacher_forced']=dev_eval()
 # True free categorical samples. No training image/codec grid supplied to prior.
 pairs=[(cl,seed) for seed in PILOT for cl in (0,1)];generated=p.sample(model,[x[0] for x in pairs],[x[1] for x in pairs])
 assert tuple(generated.shape)==(16,256)
 @torch.inference_mode()
 def decode(grid):
  lo=codec.decode_indices(grid.reshape(-1,16,16));return decoder.decode(F.pixel_unshuffle(lo,2))
 y=decode(generated);assert torch.isfinite(y).all()
 train_grids=train.reshape(-1,256);train_rgb=[np.array(Image.open(root/(r['id']+'.png')).convert('RGB'),dtype=np.int16) for rr in train_rows for r in rr]
 train_dh=[dhash(Image.fromarray(x.astype(np.uint8),'RGB')) for x in train_rgb]
 imgs=[];key=[]
 for i,(cl,seed) in enumerate(pairs):
  arr=(y[i].permute(1,2,0).clamp(0,1)*255).round().to(torch.uint8).numpy();im=Image.fromarray(arr,'RGB');fn=f'{classes[cl]}-{seed}.png';im.save(out/fn);imgs.append(im)
  hamming=int((train_grids!=generated[i]).sum(1).min());nearest=min(float(np.abs(arr.astype(np.int16)-v0).mean()) for v0 in train_rgb);near_dh=min(int(np.count_nonzero(dhash(im)!=h)) for h in train_dh)
  key.append(dict(cl=classes[cl],seed=seed,file=fn,sha256=c.sha(out/fn),nearest_train_grid_hamming=hamming,nearest_train_rgb128_mae=nearest,nearest_train_dhash_hamming=near_dh,exact_train_grid_copy=hamming==0,exact_train_rgb128_copy=nearest==0))
 order=list(range(16));random.Random(88379).shuffle(order);blind=[]
 for j in range(0,16,8):
  sheet=Image.new('RGB',(4*148,2*156),'#131922');d=ImageDraw.Draw(sheet)
  for h,idx in enumerate(order[j:j+8]):
   x=h%4*148+10;y=h//4*156+4;sheet.paste(imgs[idx],(x,y));d.text((x,y+130),f'ID {j+h+1:02}',fill='white');blind.append(dict(id=j+h+1,**key[idx]))
  sheet.save(out/f'blind-generation-{j//8+1}.png')
 (out/'blind-key.json').write_text(json.dumps(blind))
 rep.update(generated_seeds=list(PILOT),held_seeds_not_run=list(HELD),unique_generated_grids=int(torch.unique(generated,dim=0).shape[0]),exact_train_grid_copies=sum(x['exact_train_grid_copy'] for x in key),exact_train_rgb128_copies=sum(x['exact_train_rgb128_copy'] for x in key),independent_visual_pending=True)
 assert c.tensor_hash(codec)==codec_hash and c.tensor_hash(decoder)==dec_hash
 (out/'prior-report.json').write_text(json.dumps(rep,indent=2))
 credits=[{k:r[k] for k in ('source_url','license','license_url','credit','crop_box','split')} for r in rows];(out/'public-attribution.json').write_text(json.dumps(dict(sources=credits,modification='Train-only source photos encoded to discrete grid; generated output from class+BOS categorical sampling; no source or source code grids in artifact.'),indent=2))
 canvas=Image.new('RGB',(800,480),'#151d25');d=ImageDraw.Draw(canvas);d.text((20,15),'Causal prior cross-entropy, actual 100-step means',fill='white')
 curve=[sum(x['nll'] for x in logs[i:i+100])/len(logs[i:i+100]) for i in range(0,len(logs),100)];hi=max(curve)*1.1;pts=[(55+(i+1)*700/10,420-x/hi*350) for i,x in enumerate(curve)];d.line(pts,fill='#69e7bb',width=3)
 for x,y0 in pts:d.ellipse((x-3,y0-3,x+3,y0+3),fill='#69e7bb')
 canvas.save(out/'actual-curves.png')
 print('ORIGIN_PRIOR_FINAL',json.dumps({k:x for k,x in rep.items() if k!='logs'}),flush=True)
if __name__=='__main__':main()
