"""Fresh same-data chair-only masked bidirectional versus causal prior."""
import argparse,pathlib,json,random,time,math,torch,numpy as np
from PIL import Image,ImageDraw
from torch.nn import functional as F
import prior_core as p
import chair_prior_core as q
import masked_prior_core as mp
import vq_core as v
import scratch_core as c
import runner_io as rio
import diversity_core as f
MANIFEST='74af16c33f92600d5bfbf5b2ea32d252171a4c916dd2d7c780045c0c9445e778'
OLD='18610771e55115106f583bbdc5930e5de60f945da22f403bb71d95574e4ea94c'
DEV='2abea8abee939cdff0f913a617a4c82bc570a215220a8a7cfd38c5c982a19067'
INITIAL='10420c2e20862a2eef87b3d9e348fe566a677a42fddc5afe9cc6f31495ba77b4'
DECODER='359e285e680318ed7d084399f36cf7afb90593bfc013e6998e72d1f36bbaed12'
CODEC='0b15193de9b4197d8a6fc98e133ff09ade846cab5a739452f0f2cc9a9b65c6ab'
PILOT=mp.PILOT;HELD=mp.HELD
def dhash(img):
 x=np.asarray(img.convert('L').resize((9,8),Image.Resampling.LANCZOS));return (x[:,1:]>x[:,:-1]).reshape(-1)
def main():
 ap=argparse.ArgumentParser()
 for k in ('manifest','old-manifest','dev-manifest','data','out'):ap.add_argument('--'+k,required=True)
 ap.add_argument('--fetch-only',action='store_true');ap.add_argument('--decoder');ap.add_argument('--codec')
 z=ap.parse_args();assert not set(PILOT)&set(HELD)
 for path,sha in ((z.manifest,MANIFEST),(z.old_manifest,OLD),(z.dev_manifest,DEV)):assert c.sha(pathlib.Path(path))==sha
 m=json.load(open(z.manifest));rows=m['rows'];q.validate(m,json.load(open(z.old_manifest))['rows'],json.load(open(z.dev_manifest))['rows'])
 root=pathlib.Path(z.data);classes=('chair',)
 if z.fetch_only:
  root.mkdir(exist_ok=False);rio.fetch_all(rows,root);print('ORIGIN_MASKED_PRIOR_SOURCE_PASS',len(rows),flush=True);return
 assert torch.__version__.startswith('2.4.1') and z.codec and z.decoder
 for path,sha in ((z.decoder,DECODER),(z.codec,CODEC)):assert c.sha(pathlib.Path(path))==sha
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
 train_rows=group('chair','train');assert len(train_rows)==64
 # Both arms have identical train64 grids; no DEV loaded before freeze.
 trainB=encode(torch.stack([load(r) for r in train_rows])).clone()
 models=dict(zip(('A','B'),mp.models(421)));initial=c.tensor_hash(models['A']);assert initial==INITIAL==c.tensor_hash(models['B'])
 opts={arm:torch.optim.AdamW(model.parameters(),lr=3e-4,foreach=False) for arm,model in models.items()}
 out=pathlib.Path(z.out);out.mkdir(exist_ok=False);logs=[];start=time.monotonic()
 print('ORIGIN_MASKED_PRIOR_PREFLIGHT_PASS',sum(x.numel() for x in models['A'].parameters()),initial,codec_hash,dec_hash,flush=True)
 for n in range(1000):
  if time.monotonic()-start>=420:break
  ix,mask,sched=mp.plan(n);target=trainB[list(ix)];sa,sb=mp.inputs(target,mask)
  aa=mp.update(models['A'],opts['A'],sa,target,mask,'A');bb=mp.update(models['B'],opts['B'],sb,target,mask,'B')
  assert aa['target_count']==bb['target_count']==640 and aa['target_sha256']==bb['target_sha256'] and aa['mask_sha256']==bb['mask_sha256']
  pair={'A':aa,'B':bb};logs.append(dict(schedule_sha256=sched,**pair))
  if n==0 or (n+1)%100==0:print('ORIGIN_MASKED_PRIOR_STEP',n+1,pair,flush=True)
 assert c.tensor_hash(codec)==codec_hash and c.tensor_hash(decoder)==dec_hash
 checkpoints={}
 for arm,model in models.items():
  path=out/f'{arm}-frozen.pt';torch.save(dict(weights=model.state_dict(),steps=len(logs),initial_hash=initial,codec_sha256=CODEC,decoder_sha256=DECODER,classes=classes,grid=[16,16],K=64,width=mp.W,layers=mp.LAYERS,heads=mp.HEADS,attention='causal' if arm=='A' else 'bidirectional',mask_token=mp.MASK),path)
  re=mp.Prior(arm=='A');re.load_state_dict(torch.load(path,weights_only=True,map_location='cpu')['weights'],strict=True);assert c.tensor_hash(re)==c.tensor_hash(model);model.eval().requires_grad_(False);checkpoints[arm]=c.sha(path)
 rep=dict(steps_per_arm=len(logs),aggregate_updates=2*len(logs),target_tokens_per_arm=sum(x['A']['target_count'] for x in logs),optimizer_seconds={arm:sum(x[arm]['optimizer_seconds'] for x in logs) for arm in ('A','B')},training_wall_seconds=time.monotonic()-start,parameters=sum(x.numel() for x in models['A'].parameters()),initial_hash=initial,checkpoint_sha256=checkpoints,codec_tensor_hash=codec_hash,decoder_tensor_hash=dec_hash,logs=logs)
 (out/'prior-report.json').write_text(json.dumps(rep,indent=2));print('ORIGIN_MASKED_PRIOR_TRAIN_FINAL',rep['steps_per_arm'],rep['optimizer_seconds'],flush=True)
 if len(logs)!=1000:raise RuntimeError('partial comparison, no generation')
 @torch.inference_mode()
 def dev_eval():
  stats={};rr=group('chair','dev');assert len(rr)==12;codes=encode(torch.stack([load(r) for r in rr]));pos,uni=p.baselines(trainB[None])
  for count in (64,128,192,256):
   mask=torch.zeros_like(codes,dtype=torch.bool);g=torch.Generator().manual_seed(99301+count)
   for i in range(len(codes)):mask[i,torch.randperm(256,generator=g)[:count]]=True
   sa,sb=mp.inputs(codes,mask)
   vals={}
   for arm,seq in [('A',sa),('B',sb)]:
    pred=mp.loss_sites(models[arm](seq),mask,arm);nll=float(F.cross_entropy(pred,codes[mask]));vals[arm]=dict(nll=nll,perplexity=math.exp(nll))
   stats[str(count)]=vals
  stats['all_mask_train_only_baselines']=dict(position_nll=float(p.baseline_nll(pos,codes,0)),unigram_nll=float(-uni[0][codes].log().mean()))
  return stats
 rep['dev_masked_sites_descriptive']=dev_eval()
 pairs=[(arm,seed) for arm in ('A','B') for seed in PILOT];a=mp.sample_causal(models['A'],list(PILOT));b,trace=mp.sample_masked(models['B'],list(PILOT),return_trace=True)
 for i in range(1,9):
  old=trace[i-1]!=mp.MASK;assert torch.equal(trace[i][old],trace[i-1][old]);assert ((trace[i]!=mp.MASK).sum(1)==32*i).all()
 generated=torch.cat([a,b]);assert tuple(generated.shape)==(16,256);rep['masked_reveal_counts']=[int((t[0]!=mp.MASK).sum()) for t in trace]
 @torch.inference_mode()
 def decode(grid):
  lo=codec.decode_indices(grid.reshape(-1,16,16));return decoder.decode(F.pixel_unshuffle(lo,2))
 y=decode(generated);assert torch.isfinite(y).all()
 train_grids=trainB;train_rgb=[np.array(Image.open(root/(r['id']+'.png')).convert('RGB'),dtype=np.int16) for r in train_rows]
 train_dh=[dhash(Image.fromarray(x.astype(np.uint8),'RGB')) for x in train_rgb]
 imgs=[];key=[]
 for i,(arm,seed) in enumerate(pairs):
  arr=(y[i].permute(1,2,0).clamp(0,1)*255).round().to(torch.uint8).numpy();im=Image.fromarray(arr,'RGB');fn=f'{arm}-{seed}.png';im.save(out/fn);imgs.append(im)
  hamming=int((train_grids!=generated[i]).sum(1).min());nearest=min(float(np.abs(arr.astype(np.int16)-v0).mean()) for v0 in train_rgb);near_dh=min(int(np.count_nonzero(dhash(im)!=h)) for h in train_dh)
  key.append(q.output_key(arm,seed,c.sha(out/fn),hamming,nearest,near_dh))
 order=list(range(16));random.Random(88379).shuffle(order);blind=[]
 for j in range(0,16,8):
  sheet=Image.new('RGB',(4*148,2*156),'#131922');d=ImageDraw.Draw(sheet)
  for h,idx in enumerate(order[j:j+8]):
   x=h%4*148+10;y=h//4*156+4;sheet.paste(imgs[idx],(x,y));d.text((x,y+130),f'ID {j+h+1:02}',fill='white');blind.append(dict(id=j+h+1,**key[idx]))
  sheet.save(out/f'blind-generation-{j//8+1}.png')
 (out/'blind-key.json').write_text(json.dumps(blind))
 rep.update(generated_seeds=list(PILOT),held_seeds_not_run=list(HELD),unique_generated_grids={arm:int(torch.unique(generated[i*8:(i+1)*8],dim=0).shape[0]) for i,arm in enumerate(('A','B'))},exact_train_grid_copies=sum(x['exact_train_grid_copy'] for x in key),exact_train_rgb128_copies=sum(x['exact_train_rgb128_copy'] for x in key),independent_visual_pending=True)
 assert c.tensor_hash(codec)==codec_hash and c.tensor_hash(decoder)==dec_hash
 (out/'prior-report.json').write_text(json.dumps(rep,indent=2))
 credits=[{k:r[k] for k in ('source_url','license','license_url','credit','crop_box','split')} for r in rows];(out/'public-attribution.json').write_text(json.dumps(dict(sources=credits,modification='Train-only source photos encoded to discrete grid; A free causal and B all-mask categorical refinement; no source or source code grids in artifact.'),indent=2))
 canvas=Image.new('RGB',(800,480),'#151d25');d=ImageDraw.Draw(canvas);d.text((20,15),'Descriptive training CE, causal vs masked; different contexts',fill='white')
 curves=[[sum(x[arm]['nll'] for x in logs[i:i+100])/len(logs[i:i+100]) for i in range(0,len(logs),100)] for arm in ('A','B')];hi=max(max(v) for v in curves)*1.1
 for curve,col in zip(curves,('#69e7bb','#e6b3ff')):
  pts=[(55+(i+1)*700/10,420-x/hi*350) for i,x in enumerate(curve)];d.line(pts,fill=col,width=3)
  for x,y0 in pts:d.ellipse((x-3,y0-3,x+3,y0+3),fill=col)
 d.text((20,450),'A green: causal / B purple: masked bidirectional (not quality comparison)',fill='white')
 canvas.save(out/'actual-curves.png')
 print('ORIGIN_MASKED_PRIOR_FINAL',json.dumps({k:x for k,x in rep.items() if k!='logs'}),flush=True)
if __name__=='__main__':main()
