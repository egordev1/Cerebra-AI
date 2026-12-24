"""Train-only fixed800 matched K64/K256 known-input codec comparison; no evaluation or prior."""
import argparse,pathlib,json,time,os,signal,hashlib,torch,numpy as np
from PIL import Image,ImageDraw
from torch.nn import functional as F
import vq_core as v
import scratch_core as c
import runner_io as rio
import vq_adapt_core as ac
import rate_core as r
MANIFEST='a47d42edd14db366518052ac22791c8548884529eef52ccf815cf503eebda4c4'
OLD76='74af16c33f92600d5bfbf5b2ea32d252171a4c916dd2d7c780045c0c9445e778'
OLD64='18610771e55115106f583bbdc5930e5de60f945da22f403bb71d95574e4ea94c'
PARENT='f797a10d00ddd9de17a53141a78cbc19a7f877251a8bcbe88a17b138bbd5caad'
ORIGINAL='0b15193de9b4197d8a6fc98e133ff09ade846cab5a739452f0f2cc9a9b65c6ab'
DECODER='359e285e680318ed7d084399f36cf7afb90593bfc013e6998e72d1f36bbaed12'
ADAPT_REPORT='4c84c19d1d15afe13356e154daefbed725c8e3052015aa80aac06fd68f887fce'
RES='300aff5ae7bcbdcec349627e404851b9d6bad5e69c9a54d564c14fb0f3ae8a35'
PAL='f87cd6129b5f9ab196324ae446da5d2d98bebd7479e4a75164a2b2e0bc484a1f'
def sha(b):return hashlib.sha256(b).hexdigest()
def fail_alarm(*_):raise TimeoutError('fixed phase time budget exhausted')
def main():
 ap=argparse.ArgumentParser()
 for k in ('manifest','old-76','old-64','data','out'):ap.add_argument('--'+k,required=True)
 ap.add_argument('--fetch-only',action='store_true');ap.add_argument('--codec');ap.add_argument('--decoder');ap.add_argument('--adapt-report');z=ap.parse_args()
 for path,h in ((z.manifest,MANIFEST),(z.old_76,OLD76),(z.old_64,OLD64)):assert c.sha(pathlib.Path(path))==h
 m=json.load(open(z.manifest));train=ac.validate(m,json.load(open(z.old_76))['rows'],json.load(open(z.old_64))['rows']);assert len(train)==128
 root=pathlib.Path(z.data)
 if z.fetch_only:
  root.mkdir(exist_ok=False);rio.fetch_all(train,root);print('ORIGIN_VQ_RATE_TRAIN_SOURCE_PASS',len(train),flush=True);return
 import PIL
 assert torch.__version__.startswith('2.4.1') and PIL.__version__=='11.3.0' and z.codec and z.decoder and z.adapt_report
 assert {p.name for p in root.iterdir()}=={x['id']+'.png' for x in train}
 for x in train:assert c.sha(c.valid_path(root,x['id']+'.png'))==x['normalized_sha256']
 for path,h in ((z.codec,PARENT),(z.decoder,DECODER),(z.adapt_report,ADAPT_REPORT)):assert c.sha(pathlib.Path(path))==h
 report=json.load(open(z.adapt_report));assert report['schema']=='synthesis-uria-origin-chair-codec-adaptation-controls-v1' and report['run_id']==51474618170 and report['offline_validation']['strict_gate_pass'] is False;assert report['complete_fixed800'] is True and report['steps_per_arm']==800 and report['checkpoint_sha256']['B']==PARENT and report['dev_evaluated'] is False and report['aux_evaluated'] is False and report['generated_count']==0
 # GitHub job epoch explicitly set before checkout/install, capped20m. Source guard900s external.
 deadline=int(os.environ['JOB_START_EPOCH'])+1200
 assert time.time()+240<deadline,'not enough wall time before initialization'
 torch.set_num_threads(4);torch.use_deterministic_algorithms(True);signal.signal(signal.SIGALRM,fail_alarm)
 ck=torch.load(z.codec,weights_only=True,map_location='cpu')
 assert set(ck)=={'weights','palette','steps','initial_hash','grid','K','D','bits','decoder_sha256','parent_codec_sha256'}
 assert ck['steps']==800 and ck['grid']==[16,16] and ck['K']==64 and ck['D']==16 and ck['bits']==1536 and ck['decoder_sha256']==DECODER and ck['parent_codec_sha256']==ORIGINAL
 base=v.model(421);base.load_state_dict(ck['weights'],strict=True);base.eval().requires_grad_(False)
 assert report['final_component_hashes']['B']==ac.component_hashes(base);base_hash=c.tensor_hash(base);base_parts=ac.component_hashes(base)
 pal64=ck['palette'];assert tuple(pal64.shape)==(64,3) and sha(pal64.numpy().tobytes())==PAL
 residual=c.freeze_decoder(c.UriaResidualAE());residual.load_state_dict(torch.load(z.decoder,weights_only=True,map_location='cpu')['weights'],strict=True);assert c.tensor_hash(residual)==RES
 def load(x):
  a=np.array(Image.open(root/(x['id']+'.png')).convert('RGB'),dtype=np.float32);return torch.from_numpy(a).permute(2,0,1)/255
 # Exact TRAIN-only sorted pool. No DEV/AUX/final source rows loaded by fetch or this run.
 pool=F.interpolate(torch.stack([load(x) for x in train]),size=64,mode='bilinear',align_corners=False,antialias=True);assert tuple(pool.shape)==(128,3,64,64)
 init_start=time.monotonic();signal.alarm(min(120,max(1,int(deadline-time.time()-120))))
 try:extra,append_stats=r.train_append(base,pool);pal256=r.fit_palette256(pool);a,b=r.clones(base,extra)
 finally:signal.alarm(0)
 init_seconds=time.monotonic()-init_start
 assert time.time()+120<deadline,'not enough wall time after initialization'
 models={'A64':a,'B256':b};pals={'A64':pal64,'B256':pal256}
 init_hashes={k:c.tensor_hash(x) for k,x in models.items()};init_parts={k:ac.component_hashes(x) for k,x in models.items()}
 pal_hashes={k:sha(x.numpy().tobytes()) for k,x in pals.items()}
 old_prefix_hash=sha(base.codebook.weight.detach().numpy().tobytes())
 assert old_prefix_hash==sha(b.codebook.weight[:64].detach().numpy().tobytes()) and torch.equal(a.codebook.weight,b.codebook.weight[:64])
 assert init_hashes['A64']==base_hash and init_parts['A64']['encoder']==init_parts['B256']['encoder'] and init_parts['A64']['decoder']==init_parts['B256']['decoder']
 opts={k:torch.optim.AdamW(x.parameters(),lr=3e-4,foreach=False) for k,x in models.items()}
 out=pathlib.Path(z.out);out.mkdir(exist_ok=False);logs=[];exposure=[0]*128;schedule_hash=hashlib.sha256();input_hash=hashlib.sha256();start=time.monotonic()
 print('ORIGIN_VQ_RATE_PREFLIGHT_PASS',json.dumps(dict(initial_hashes=init_hashes,init_parts=init_parts,append=append_stats,init_seconds=init_seconds,palette_hashes=pal_hashes,old_prefix_hash=old_prefix_hash)),flush=True)
 for n in range(800):
  if time.monotonic()-start>=420 or time.time()+60>=deadline:break
  ix,flip,sch=r.plan(n);x=torch.stack([pool[k].flip(2) if flip[j] else pool[k] for j,k in enumerate(ix)])
  ih=sha(x.numpy().tobytes());pair={}
  for k in ('A64','B256'):
   assert sha(x.numpy().tobytes())==ih;pair[k]=r.update(models[k],opts[k],x);assert sha(x.numpy().tobytes())==ih
  for k in ix:exposure[k]+=1
  schedule_hash.update(bytes.fromhex(sch));input_hash.update(bytes.fromhex(ih));logs.append(pair)
  if n==0 or (n+1)%100==0:print('ORIGIN_VQ_RATE_STEP',n+1,pair,flush=True)
 if len(logs)!=800:raise RuntimeError('partial comparison, no output candidates/evaluation')
 assert sum(exposure)==3200 and c.tensor_hash(base)==base_hash and c.tensor_hash(residual)==RES and {k:sha(x.numpy().tobytes()) for k,x in pals.items()}==pal_hashes
 assert time.time()+35<deadline
 # Train-only codebook use: aggregate histograms, no grids/IDs serialized.
 occ={};checks={};parts={};final_hashes={}
 with torch.inference_mode():
  for k,model in models.items():
   K=64 if k=='A64' else 256;model.eval().requires_grad_(False);ids=torch.cat([model(x)['ids'] for x in pool.split(4)])
   o=r.occupancy_rate(ids,K);o['histogram_aggregate']=torch.bincount(ids.reshape(-1),minlength=K).tolist();occ[k]=o;assert sum(o['histogram_aggregate'])==128*256
   path=out/f'{k}-codec-frozen.pt';torch.save(dict(weights=model.state_dict(),palette=pals[k],steps=800,initial_hash=init_hashes[k],grid=[16,16],K=K,D=16,bits=1536 if K==64 else 2048,decoder_sha256=DECODER,parent_codec_sha256=PARENT),path)
   re=v.model(421)
   if K==256:re.codebook=torch.nn.Embedding(256,16)
   re.load_state_dict(torch.load(path,weights_only=True,map_location='cpu')['weights'],strict=True);assert c.tensor_hash(re)==c.tensor_hash(model)
   checks[k]=c.sha(path);parts[k]=ac.component_hashes(model);final_hashes[k]=c.tensor_hash(model)
 assert c.tensor_hash(base)==base_hash and c.tensor_hash(residual)==RES and {k:sha(x.numpy().tobytes()) for k,x in pals.items()}==pal_hashes
 # Source ID-independent aggregate evidence. No per-image grids or exposures exported.
 curve={k:[sum(x[k]['recon_mae'] for x in logs[i:i+100])/100 for i in range(0,800,100)] for k in models}
 rep=dict(scope='Matched K64 vs K256 train-only known-input codec; extra train-only initialized code vectors and capacity differ, not a pure one-variable test. No DEV/AUX/final evaluation, no generation.',steps_per_arm=800,aggregate_updates=1600,train_count=128,batch=4,matched_shared_schedule=True,schedule_sha256_aggregate=schedule_hash.hexdigest(),input_sha256_aggregate=input_hash.hexdigest(),train_exposure_summary={'unique':sum(x>0 for x in exposure),'min':min(exposure),'max':max(exposure),'total':sum(exposure)},optimizer_seconds={k:sum(x[k]['optimizer_seconds'] for x in logs) for k in models},training_wall_seconds=time.monotonic()-start,initialization_seconds=init_seconds,parameters={'A64':91763,'B256':94835},grid=[16,16],latent_D=16,bits={'A64':1536,'B256':2048},initial_hashes=init_hashes,initial_component_hashes=init_parts,base_frozen_hash=base_hash,base_frozen_components=base_parts,first64_initial_bitwise_equal=True,old_prefix_initial_sha256=old_prefix_hash,append_stats=append_stats,final_component_hashes=parts,final_tensor_hashes=final_hashes,checkpoint_sha256=checks,residual_decoder_tensor_hash=RES,palette_hashes=pal_hashes,palette256_recipe=dict(K=256,seed=73,iterations=25,train_only=True,bits=2048),train_occupancy=occ,train_occupancy_B_pass=r.occupancy_pass(occ['B256']),curve_100step_mean_mae=curve,complete_fixed800=True,dev_evaluated=False,aux_evaluated=False,private_final_evaluated=False,generated_count=0)
 (out/'rate-report.json').write_text(json.dumps(rep,indent=2));print('ORIGIN_VQ_RATE_FINAL',json.dumps(rep),flush=True)
 canvas=Image.new('RGB',(800,480),'#151d25');d=ImageDraw.Draw(canvas);d.text((20,15),'Known-input training reconstruction MAE, actual 100-step means',fill='white')
 hi=max(max(y) for y in curve.values())*1.1
 for k,col in [('A64','#69e7bb'),('B256','#e6b3ff')]:
  pts=[(55+(i+1)*700/8,420-y/hi*350) for i,y in enumerate(curve[k])];d.line(pts,fill=col,width=3)
  for x,y in pts:d.ellipse((x-3,y-3,x+3,y+3),fill=col)
 d.text((20,450),'A64 green / B256 purple; no free generation',fill='white');canvas.save(out/'actual-curves.png')
if __name__=='__main__':main()
