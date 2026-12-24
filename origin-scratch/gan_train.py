"""One fixed direct image GAN lesson. Only exact public chair train128/DEV12; no private data."""
import argparse,pathlib,json,random,time,os,torch,numpy as np,hashlib
from PIL import Image,ImageDraw
from torch.nn import functional as F
import gan_core as a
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
def digest(b):return hashlib.sha256(b).hexdigest()
def plan(n):
 if not 0<=n<1000:raise ValueError('step')
 rng=torch.Generator().manual_seed(9201+n*100003);ix=torch.randint(0,128,(4,),generator=rng);flip=torch.rand(4,generator=rng)<.5
 return ix.tolist(),flip.tolist(),digest(ix.numpy().tobytes()+flip.numpy().tobytes())
def png(y):return Image.fromarray((y.permute(1,2,0).clamp(0,1)*255).round().to(torch.uint8).numpy(),'RGB')
def dhash(img):
 x=np.asarray(img.convert('L').resize((9,8),Image.Resampling.LANCZOS));return (x[:,1:]>x[:,:-1]).reshape(-1)
def nearest(img,rgb,dh):
 if not rgb or len(rgb)!=len(dh):raise ValueError('references')
 arr=np.array(img,dtype=np.int16);mae=min(float(np.abs(arr-x).mean()) for x in rgb);d=min(int(np.count_nonzero(dhash(img)!=x)) for x in dh)
 return {'nearest_rgb_mae_0_255':mae,'nearest_dhash_distance':d,'exact_rgb_copy':mae==0,'near_copy_gate_fail':mae==0 or d<=4}
def load_codec(path,arm):
 assert c.sha(pathlib.Path(path))==CK[arm]
 ck=torch.load(path,weights_only=True,map_location='cpu');g=16 if arm=='A16' else 32
 assert set(ck)=={'weights','palette','steps','initial_hash','grid','K','D','bits','decoder_sha256','parent_codec_sha256'}
 assert ck['steps']==800 and ck['grid']==[g,g] and ck['K']==64 and ck['D']==16 and ck['bits']==g*g*6 and ck['decoder_sha256']==DECODER and ck['parent_codec_sha256']==PARENT
 m=v.model(421)
 if g==32:m=s.grid32(m)
 m.load_state_dict(ck['weights'],strict=True);m.eval().requires_grad_(False)
 assert c.tensor_hash(m)==TENSOR[arm] and all(torch.isfinite(t).all() for t in m.state_dict().values());return m
def source_guard(rows):
 if len(rows)!=140 or sum(x['split']=='train' for x in rows)!=128 or sum(x['split']=='dev' for x in rows)!=12 or len({x['id'] for x in rows})!=140:raise ValueError('fixed sources')
 if any(x['source_bytes']<=0 or x['source_bytes']>4*1024**2 for x in rows) or sum(x['source_bytes'] for x in rows)>200*1024**2:raise ValueError('source cap')
def budget(deadline,reserve):
 if time.time()+reserve>=deadline:raise TimeoutError('insufficient remaining wall time')
def main():
 ap=argparse.ArgumentParser()
 for k in ('manifest','old-76','old-64','data','out'):ap.add_argument('--'+k,required=True)
 ap.add_argument('--fetch-only',action='store_true');ap.add_argument('--a-codec');ap.add_argument('--b-codec');ap.add_argument('--decoder');z=ap.parse_args()
 for path,h in ((z.manifest,MANIFEST),(z.old_76,OLD76),(z.old_64,OLD64)):assert c.sha(pathlib.Path(path))==h
 m=json.load(open(z.manifest));train=ac.validate(m,json.load(open(z.old_76))['rows'],json.load(open(z.old_64))['rows']);train=sorted(train,key=lambda r:r['id']);dev=sorted([r for r in m['rows'] if r['split']=='dev'],key=lambda r:r['id'])
 source_guard(train+dev);assert not set(a.PILOT)&set(a.HELD)
 root=pathlib.Path(z.data)
 if z.fetch_only:
  root.mkdir(exist_ok=False);rio.fetch_all(train+dev,root);print('ORIGIN_DIRECT_GAN_SOURCE_PASS',140,flush=True);return
 import PIL
 assert torch.__version__.startswith('2.4.1') and PIL.__version__=='11.3.0' and z.a_codec and z.b_codec and z.decoder
 assert {p.name for p in root.iterdir()}=={x['id']+'.png' for x in train+dev}
 for x in train:assert c.sha(c.valid_path(root,x['id']+'.png'))==x['normalized_sha256']
 deadline=int(os.environ['JOB_START_EPOCH'])+1200;budget(deadline,200)
 torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
 def load(r):
  x=np.array(Image.open(root/(r['id']+'.png')).convert('RGB'),dtype=np.float32);return torch.from_numpy(x).permute(2,0,1)/255
 originals=torch.stack([load(x) for x in train]);pool=F.interpolate(originals,size=64,mode='bilinear',align_corners=False,antialias=True);assert tuple(pool.shape)==(128,3,64,64)
 g,d=a.models();go,do=a.optimizers(g,d);initial={'G':c.tensor_hash(g),'D':c.tensor_hash(d)}
 assert sum(x.numel() for x in g.parameters())==323107 and sum(x.numel() for x in d.parameters())==331585
 logs=[];start=time.monotonic();sh=hashlib.sha256();exposure=[0]*128
 print('ORIGIN_DIRECT_GAN_PREFLIGHT',json.dumps({'initial_hashes':initial,'train_count':128}),flush=True)
 for n in range(1000):
  if time.monotonic()-start>=420 or time.time()+60>=deadline:break
  ix,flip,schedule=plan(n);sh.update(bytes.fromhex(schedule));x=torch.stack([pool[i].flip(2) if f else pool[i] for i,f in zip(ix,flip)])
  logs.append(a.step(g,d,go,do,x,n))
  for i in ix:exposure[i]+=1
  if n==0 or (n+1)%100==0:print('ORIGIN_DIRECT_GAN_STEP',n+1,logs[-1],flush=True)
 assert len(logs)==1000 and sum(exposure)==4000
 train_wall=time.monotonic()-start;budget(deadline,60)
 # Both exact checkpoints frozen before DEV bytes, codec references or actual generation.
 out=pathlib.Path(z.out);out.mkdir(exist_ok=False);checks={};frozen={}
 for k,m0 in [('G',g),('D',d)]:
  m0.eval().requires_grad_(False);path=out/f'{k}-gan-frozen.pt'
  torch.save(dict(weights=m0.state_dict(),steps=1000,initial_seed=421 if k=='G' else 422,initial_hash=initial[k],architecture='direct_rgb64_gan',role=k,latent_dim=64,classes=['chair']),path)
  re=a.Generator() if k=='G' else a.Discriminator();re.load_state_dict(torch.load(path,weights_only=True,map_location='cpu')['weights'],strict=True);assert c.tensor_hash(re)==c.tensor_hash(m0)
  checks[k]=c.sha(path);frozen[k]=c.tensor_hash(m0)
 assert all(not x.requires_grad for m0 in (g,d) for x in m0.parameters())
 for x in dev:assert c.sha(c.valid_path(root,x['id']+'.png'))==x['normalized_sha256']
 with torch.inference_mode():
  dev64=F.interpolate(torch.stack([load(x) for x in dev]),size=64,mode='bilinear',align_corners=False,antialias=True)
  dev_scores=d(dev64);train_scores=d(pool)
  descriptive={'dev_real_score_mean':float(dev_scores.mean()),'dev_real_score_std':float(dev_scores.std(unbiased=False)),'train_real_score_mean':float(train_scores.mean()),'note':'Frozen discriminator scores descriptive only, not image quality or candidate selection.'}
 # Source-free GAN sampling, residual is the sole render stage; no VQ in generation.
 budget(deadline,45);t=time.monotonic();native_g=a.sample(g,list(a.PILOT));assert tuple(native_g.shape)==(8,3,64,64)
 assert c.sha(pathlib.Path(z.decoder))==DECODER
 dec=c.freeze_decoder(c.UriaResidualAE());dec.load_state_dict(torch.load(z.decoder,weights_only=True,map_location='cpu')['weights'],strict=True);assert c.tensor_hash(dec)==RES
 @torch.inference_mode()
 def restore(x):return torch.cat([dec.decode(F.pixel_unshuffle(y,2)) for y in x.split(4)])
 generated=restore(native_g);assert tuple(generated.shape)==(8,3,128,128) and torch.isfinite(generated).all()
 # Only after freeze + generation, VQ codecs used for duplicate references, never generator input.
 codecs={arm:load_codec(path,arm) for arm,path in zip(('A16','B32'),(z.a_codec,z.b_codec))}
 refs=[png(x) for x in torch.cat([originals,originals.flip(3)])]
 with torch.inference_mode():
  for k,codec in codecs.items():
   for x in torch.cat([pool,pool.flip(3)]).split(4):
    lo=codec.decode_indices(v.nearest(codec.encoder(x),codec.codebook.weight));refs.extend(png(y) for y in restore(lo))
 assert len(refs)==768
 rgb=[np.array(im,dtype=np.int16) for im in refs];dh=[dhash(im) for im in refs]
 imgs=[];keys=[]
 for i,seed in enumerate(a.PILOT):
  im=png(generated[i]);fn=f'GAN-{seed}.png';im.save(out/fn);imgs.append(im);keys.append(dict(seed=seed,sha256=c.sha(out/fn),**nearest(im,rgb,dh)))
 order=list(range(8));random.Random(31899).shuffle(order);blind=[];sheet=Image.new('RGB',(4*148,2*156),'#131922');draw=ImageDraw.Draw(sheet)
 for n,i in enumerate(order):
  x=n%4*148+10;y=n//4*156+4;sheet.paste(imgs[i],(x,y));draw.text((x,y+130),f'ID {n+1:02}',fill='white');blind.append(dict(id=n+1,**keys[i]))
 sheet.save(out/'blind-generation.png');(out/'blind-key.json').write_text(json.dumps(blind,indent=2))
 assert c.tensor_hash(g)==frozen['G'] and c.tensor_hash(d)==frozen['D'] and c.tensor_hash(dec)==RES and {k:c.tensor_hash(v0) for k,v0 in codecs.items()}==TENSOR
 budget(deadline,20)
 curves={k:[sum(row[k] for row in logs[i:i+100])/100 for i in range(0,1000,100)] for k in ('g_loss','d_loss')}
 rep=dict(scope='Direct own RGB64 GAN, frozen residual native128 rendering; no VQ in generator. Single chair category only; no release or held seeds.',G_updates=1000,D_updates=1000,aggregate_updates=2000,batch=4,train_count=128,dev_count=12,dev_after_checkpoint_freeze=True,source_manifest_sha256=MANIFEST,schedule_sha256=sh.hexdigest(),parameters={'G':323107,'D':331585},initial_hashes=initial,final_tensor_hashes=frozen,checkpoint_sha256=checks,decoder_sha256=DECODER,residual_tensor_hash=RES,reference_codec_sha256=CK,reference_codec_tensor_hashes=TENSOR,optimizer_seconds={'G':sum(x['g_seconds'] for x in logs),'D':sum(x['d_seconds'] for x in logs)},training_wall_seconds=train_wall,generation_and_reference_seconds=time.monotonic()-t,wall_seconds=time.monotonic()-start,dev_descriptive=descriptive,curve_100step_mean=curves,generated_seeds=list(a.PILOT),held_seeds_not_run=list(a.HELD),unique_generated_rgb=len({x['sha256'] for x in keys}),reference_count=768,reference_scope='128 originals + flips + both prior frozen codec reconstructions of train originals and flips; no source IDs exported.',copy_gate_failures=sum(x['near_copy_gate_fail'] for x in keys),private_aux_or_final_read=False,independent_visual_pending=True,visual_gate={'correct_min':7,'distinct_coherent_forms_min':3,'near_copies_max':0},held_authorized=False)
 (out/'gan-report.json').write_text(json.dumps(rep,indent=2))
 canvas=Image.new('RGB',(800,480),'#151d25');draw=ImageDraw.Draw(canvas);draw.text((20,15),'GAN actual mean hinge losses (not quality scores)',fill='white')
 low=min(0,min(min(x) for x in curves.values()));hi=max(max(x) for x in curves.values());span=max(hi-low,1e-6)
 for k,col in [('g_loss','#69e7bb'),('d_loss','#e6b3ff')]:
  pts=[(55+(i+1)*700/10,420-(y-low)/span*350) for i,y in enumerate(curves[k])];draw.line(pts,fill=col,width=3)
 draw.text((20,450),'G green / D purple; fixed 1000 pairs, no quality selection',fill='white');canvas.save(out/'actual-curves.png')
 print('ORIGIN_DIRECT_GAN_FINAL',json.dumps(rep),flush=True)
if __name__=='__main__':main()
