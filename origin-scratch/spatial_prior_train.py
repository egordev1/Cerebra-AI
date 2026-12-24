"""Fresh matched spatial-prior system comparison. Public source guard; no private data or old priors."""
import argparse,pathlib,json,random,time,math,os,torch,numpy as np,hashlib
from PIL import Image,ImageDraw
from torch.nn import functional as F
import spatial_prior_core as q
import spatial_core as s
import vq_core as v
import vq_adapt_core as ac
import scratch_core as c
import runner_io as rio
MANIFEST='a47d42edd14db366518052ac22791c8548884529eef52ccf815cf503eebda4c4'
OLD76='74af16c33f92600d5bfbf5b2ea32d252171a4c916dd2d7c780045c0c9445e778'
OLD64='18610771e55115106f583bbdc5930e5de60f945da22f403bb71d95574e4ea94c'
DECODER='359e285e680318ed7d084399f36cf7afb90593bfc013e6998e72d1f36bbaed12'
RES='300aff5ae7bcbdcec349627e404851b9d6bad5e69c9a54d564c14fb0f3ae8a35'
PARENT='f797a10d00ddd9de17a53141a78cbc19a7f877251a8bcbe88a17b138bbd5caad'
CK={'A16':'7a55ff443778d94ef9014fb8e069a71d7d9b53cd76df8d0e14041260906f169f','B32':'4ff069bce1de9c82820bdb2be5251f91ab46037fcc22179962f0b2666a7a0e24'}
TENSOR={'A16':'23340764f44e65c71d0e62273213c3b7da4cb3ac7e40cbca54d18cfe75295936','B32':'eabdf6d6dc712bc7ff3af9ed6bf35d2f3bc7d8ab8a7b51690cda79445de578e1'}
def digest(a):return hashlib.sha256(a).hexdigest()
def png(y):return Image.fromarray((y.permute(1,2,0).clamp(0,1)*255).round().to(torch.uint8).numpy(),'RGB')
def load_codec(path,arm):
 assert c.sha(pathlib.Path(path))==CK[arm]
 ck=torch.load(path,weights_only=True,map_location='cpu');g=16 if arm=='A16' else 32
 assert set(ck)=={'weights','palette','steps','initial_hash','grid','K','D','bits','decoder_sha256','parent_codec_sha256'}
 assert ck['steps']==800 and ck['grid']==[g,g] and ck['K']==64 and ck['D']==16 and ck['bits']==g*g*6 and ck['decoder_sha256']==DECODER and ck['parent_codec_sha256']==PARENT
 m=v.model(421)
 if g==32:m=s.grid32(m)
 m.load_state_dict(ck['weights'],strict=True);m.eval().requires_grad_(False)
 assert c.tensor_hash(m)==TENSOR[arm] and all(torch.isfinite(t).all() for t in m.state_dict().values())
 return m
def main():
 ap=argparse.ArgumentParser()
 for k in ('manifest','old-76','old-64','data','out'):ap.add_argument('--'+k,required=True)
 ap.add_argument('--fetch-only',action='store_true');ap.add_argument('--a-codec');ap.add_argument('--b-codec');ap.add_argument('--decoder');z=ap.parse_args()
 for path,h in ((z.manifest,MANIFEST),(z.old_76,OLD76),(z.old_64,OLD64)):assert c.sha(pathlib.Path(path))==h
 m=json.load(open(z.manifest));train=ac.validate(m,json.load(open(z.old_76))['rows'],json.load(open(z.old_64))['rows']);train=sorted(train,key=lambda r:r['id']);dev=sorted([r for r in m['rows'] if r['split']=='dev'],key=lambda r:r['id'])
 assert len(train)==128 and len(dev)==12 and not set(q.PILOT)&set(q.HELD)
 root=pathlib.Path(z.data)
 if z.fetch_only:
  root.mkdir(exist_ok=False);rio.fetch_all(train+dev,root);print('ORIGIN_SPATIAL_PRIOR_SOURCE_PASS',140,flush=True);return
 import PIL
 assert torch.__version__.startswith('2.4.1') and PIL.__version__=='11.3.0' and z.a_codec and z.b_codec and z.decoder
 assert {p.name for p in root.iterdir()}=={x['id']+'.png' for x in train+dev}
 # Only training bytes read before checkpoint freeze. DEV byte verification deferred.
 for x in train:assert c.sha(c.valid_path(root,x['id']+'.png'))==x['normalized_sha256']
 deadline=int(os.environ['JOB_START_EPOCH'])+1200
 assert time.time()+240<deadline
 torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
 codecs={arm:load_codec(path,arm) for arm,path in zip(q.ARMS,(z.a_codec,z.b_codec))}
 assert c.sha(pathlib.Path(z.decoder))==DECODER
 dec=c.freeze_decoder(c.UriaResidualAE());dec.load_state_dict(torch.load(z.decoder,weights_only=True,map_location='cpu')['weights'],strict=True);assert c.tensor_hash(dec)==RES
 frozen=lambda:{**{k:c.tensor_hash(v0) for k,v0 in codecs.items()},'Residual':c.tensor_hash(dec)}
 h=frozen();assert h=={**TENSOR,'Residual':RES}
 def load(r):
  x=np.array(Image.open(root/(r['id']+'.png')).convert('RGB'),dtype=np.float32);return torch.from_numpy(x).permute(2,0,1)/255
 @torch.inference_mode()
 def encode(arm,source):
  lo=F.interpolate(source,size=64,mode='bilinear',align_corners=False,antialias=True)
  grid=torch.cat([v.nearest(codecs[arm].encoder(x),codecs[arm].codebook.weight) for x in lo.split(4)])
  g=16 if arm=='A16' else 32
  assert tuple(grid.shape)==(len(source),g,g) and ((grid>=0)&(grid<64)).all()
  return grid
 @torch.inference_mode()
 def decode(arm,codes):
  return torch.cat([dec.decode(F.pixel_unshuffle(codecs[arm].decode_indices(x),2)) for x in codes.split(4)])
 # Pre-encode both original and exact horizontal flips, not reverse latent grids.
 start_pre=time.monotonic();pool=torch.stack([load(x) for x in train]);grids={k:(encode(k,pool),encode(k,pool.flip(3))) for k in q.ARMS}
 assert time.monotonic()-start_pre<=120 and time.time()+180<deadline
 models=q.models(421);initial={k:c.tensor_hash(m0) for k,m0 in models.items()}
 opts={k:torch.optim.AdamW(m0.parameters(),lr=3e-4,foreach=False) for k,m0 in models.items()}
 logs=[];start=time.monotonic();sh=hashlib.sha256();exposure=[0]*128
 print('ORIGIN_SPATIAL_PRIOR_PREFLIGHT',json.dumps({'params':{k:sum(p.numel() for p in m0.parameters()) for k,m0 in models.items()},'initial':initial,'frozen':h}),flush=True)
 for n in range(1000):
  if time.monotonic()-start>=420 or time.time()+180>=deadline:break
  ix,flip,schedule=q.plan(n);sh.update(bytes.fromhex(schedule))
  pair={}
  for k in q.ARMS:
   grid=torch.stack([grids[k][int(f)][i] for i,f in zip(ix,flip)])
   pair[k]=q.update(models[k],k,opts[k],grid)
  for i in ix:exposure[i]+=1
  logs.append(pair)
  if n==0 or (n+1)%100==0:print('ORIGIN_SPATIAL_PRIOR_STEP',n+1,pair,flush=True)
 assert len(logs)==1000 and sum(exposure)==4000 and frozen()==h and time.time()+150<deadline
 # Freeze all before loading/scoring DEV or actual free samples.
 out=pathlib.Path(z.out);out.mkdir(exist_ok=False);checks={};final={}
 for k,m0 in models.items():
  g=16 if k=='A16' else 32;m0.eval().requires_grad_(False);path=out/f'{k}-prior-frozen.pt'
  torch.save(dict(weights=m0.state_dict(),steps=1000,initial_seed=421,initial_hash=initial[k],grid=[g,g],K=64,width=96,layers=3,heads=4,classes=['chair'],codec_sha256=CK[k],decoder_sha256=DECODER,architecture='standard_causal' if k=='A16' else 'block_causal_2x2'),path)
  re=q.models(421)[k];re.load_state_dict(torch.load(path,weights_only=True,map_location='cpu')['weights'],strict=True);assert c.tensor_hash(re)==c.tensor_hash(m0)
  checks[k]=c.sha(path);final[k]=c.tensor_hash(m0)
 assert all(not x.requires_grad for a in models.values() for x in a.parameters())
 # Scores are descriptive across different codecs (different number of target labels).
 for x in dev:assert c.sha(c.valid_path(root,x['id']+'.png'))==x['normalized_sha256']
 scores={};devpool=torch.stack([load(x) for x in dev])
 with torch.inference_mode():
  for k,m0 in models.items():
   d=encode(k,devpool);nll=float(q.nll(m0,k,d));scores[k]={'nll_per_token':nll,'perplexity':math.exp(nll),**q.baselines(torch.cat(grids[k]),d)}
 # Generation from only class+BOS, per-image independent seed, no old or held seeds.
 assert time.time()+120<deadline
 sample_start=time.monotonic();generated={}
 for k in q.ARMS:
  generated[k]=q.native(k,q.sample(models[k],k,q.PILOT));assert len(generated[k])==8
 # Reference all128 exact train originals + both frozen codec reconstructions; memory only.
 # Also Hamming both original/native flipped train grids in respective codec (conservative).
 refs=[png(x) for x in pool]
 for k in q.ARMS:refs+= [png(x) for x in decode(k,grids[k][0])]
 assert len(refs)==384
 rgb=[np.array(im,dtype=np.int16) for im in refs];dh=[q.dhash(im) for im in refs]
 pairs=[];imgs=[];keys=[]
 for k in q.ARMS:
  y=decode(k,generated[k]);assert torch.isfinite(y).all()
  for i,seed in enumerate(q.PILOT):
   im=png(y[i]);fn=f'{k}-{seed}.png';im.save(out/fn);imgs.append(im)
   stats=q.nearest(generated[k][i],torch.cat(grids[k]),im,rgb,dh)
   key={'arm':k,'seed':seed,'sha256':c.sha(out/fn),**stats};keys.append(key)
 # Anonymous artifact sheets; reviewer sees sheets only, key sealed.
 order=list(range(16));random.Random(31799).shuffle(order);blind=[]
 for start_id in (0,8):
  sheet=Image.new('RGB',(4*148,2*156),'#131922');draw=ImageDraw.Draw(sheet)
  for i,idx in enumerate(order[start_id:start_id+8]):
   x=i%4*148+10;y=i//4*156+4;sheet.paste(imgs[idx],(x,y));draw.text((x,y+130),f'ID {start_id+i+1:02}',fill='white');blind.append(dict(id=start_id+i+1,**keys[idx]))
  sheet.save(out/f'blind-generation-{start_id//8+1}.png')
 (out/'blind-key.json').write_text(json.dumps(blind,indent=2))
 assert frozen()==h and {k:c.tensor_hash(m0) for k,m0 in models.items()}==final and time.time()+25<deadline
 curve={k:[sum(row[k]['nll'] for row in logs[i:i+100])/100 for i in range(0,1000,100)] for k in q.ARMS}
 rep=dict(scope='Fresh paired system comparison A16 standard causal vs B32 2x2 block causal; different codec, prior, sequence and rate, not matched FLOPs. Only chair. No promotion or held seeds.',steps_per_arm=1000,aggregate_updates=2000,batch=4,train_count=128,dev_count=12,dev_after_checkpoint_freeze=True,source_manifest_sha256=MANIFEST,match_schedule_sha256=sh.hexdigest(),target_labels={'A16':1024000,'B32':4096000},parameters={k:sum(p.numel() for p in m0.parameters()) for k,m0 in models.items()},initial_seed=421,initial_hashes=initial,final_tensor_hashes=final,checkpoint_sha256=checks,codec_sha256=CK,frozen_codec_decoder_tensor_hashes=h,optimizer_seconds={k:sum(x[k]['optimizer_seconds'] for x in logs) for k in q.ARMS},generation_and_reference_seconds=time.monotonic()-sample_start,preencode_seconds=start-start_pre,wall_seconds=time.monotonic()-start,dev_teacher_forced=scores,curve_100step_nll=curve,generated_seeds=list(q.PILOT),held_seeds_not_run=list(q.HELD),unique_generated_grids={k:int(torch.unique(generated[k].flatten(1),dim=0).shape[0]) for k in q.ARMS},nearest_reference_scope='128 originals and 256 corresponding codec reconstructions; Hamming respective native original+flip grids. Distances only, no source IDs.',copy_gate_failures={k:sum(x['near_copy_gate_fail'] for x in keys if x['arm']==k) for k in q.ARMS},private_aux_or_final_read=False,independent_visual_pending=True,visual_gate={'B_correct_min':7,'B_minus_A_min':3,'B_distinct_forms_min':3,'B_near_copies_max':0},held_authorized=False)
 (out/'prior-report.json').write_text(json.dumps(rep,indent=2))
 canvas=Image.new('RGB',(800,480),'#151d25');d=ImageDraw.Draw(canvas);d.text((20,15),'Actual prior training per-token CE, different codecs / not quality comparison',fill='white');hi=max(max(v0) for v0 in curve.values())*1.1
 for k,col in [('A16','#69e7bb'),('B32','#e6b3ff')]:
  pts=[(55+(i+1)*700/10,420-y/hi*350) for i,y in enumerate(curve[k])];d.line(pts,fill=col,width=3)
 d.text((20,450),'A16 green / B32 purple; no held seeds',fill='white');canvas.save(out/'actual-curves.png')
 print('ORIGIN_SPATIAL_PRIOR_FINAL',json.dumps(rep),flush=True)
if __name__=='__main__':main()
