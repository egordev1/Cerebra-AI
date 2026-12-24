"""Train-only matched codec adaptation. No DEV/AUX/final pixels or generation."""
import argparse,pathlib,json,time,os,hashlib,torch,numpy as np
from PIL import Image,ImageDraw
from torch.nn import functional as F
import vq_adapt_core as a
import vq_core as v
import scratch_core as c
import runner_io as rio
MANIFEST='a47d42edd14db366518052ac22791c8548884529eef52ccf815cf503eebda4c4'
OLD76='74af16c33f92600d5bfbf5b2ea32d252171a4c916dd2d7c780045c0c9445e778'
OLD64='18610771e55115106f583bbdc5930e5de60f945da22f403bb71d95574e4ea94c'
CODEC='0b15193de9b4197d8a6fc98e133ff09ade846cab5a739452f0f2cc9a9b65c6ab'
DECODER='359e285e680318ed7d084399f36cf7afb90593bfc013e6998e72d1f36bbaed12'
INITIAL='b9bd18eb02f8507c512aaaab3edf89dfe376222a2b4d989c3899f9faf1491d46'
def main():
 ap=argparse.ArgumentParser()
 for k in ('manifest','old-76','old-64','data','out'):ap.add_argument('--'+k,required=True)
 ap.add_argument('--fetch-only',action='store_true');ap.add_argument('--codec');ap.add_argument('--decoder');z=ap.parse_args()
 for path,sha in ((z.manifest,MANIFEST),(z.old_76,OLD76),(z.old_64,OLD64)):assert c.sha(pathlib.Path(path))==sha
 m=json.load(open(z.manifest));train=a.validate(m,json.load(open(z.old_76))['rows'],json.load(open(z.old_64))['rows'])
 root=pathlib.Path(z.data)
 if z.fetch_only:
  root.mkdir(exist_ok=False);rio.fetch_all(train,root);print('ORIGIN_VQ_ADAPT_TRAIN_SOURCE_PASS',len(train),flush=True);return
 assert torch.__version__.startswith('2.4.1') and z.codec and z.decoder
 # Only approved128 train PNGs may exist in cache; fail closed before optimization.
 assert {p.name for p in root.iterdir()}=={r['id']+'.png' for r in train}
 for r in train:assert c.sha(c.valid_path(root,r['id']+'.png'))==r['normalized_sha256']
 for path,sha in ((z.codec,CODEC),(z.decoder,DECODER)):assert c.sha(pathlib.Path(path))==sha
 # Reserve at least 180 seconds for optimization + save/report/artifact; no extension.
 job_start=int(os.environ['JOB_START_EPOCH']);deadline=job_start+1200
 assert time.time()+180<deadline,'not enough wall time before optimizer'
 torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
 ck=torch.load(z.codec,weights_only=True,map_location='cpu')
 assert ck['steps']==800 and ck['grid']==[16,16] and ck['K']==64 and ck['D']==16 and ck['bits']==1536 and ck['decoder_sha256']==DECODER
 codec=v.model(421);codec.load_state_dict(ck['weights'],strict=True);codec.eval().requires_grad_(False)
 palette=ck['palette'];assert tuple(palette.shape)==(64,3) and torch.isfinite(palette).all()
 base_hash=c.tensor_hash(codec);assert base_hash==INITIAL
 pal_hash=hashlib.sha256(palette.numpy().tobytes()).hexdigest();base_parts=a.component_hashes(codec)
 decoder=c.freeze_decoder(c.UriaResidualAE());decoder.load_state_dict(torch.load(z.decoder,weights_only=True,map_location='cpu')['weights'],strict=True);res_hash=c.tensor_hash(decoder)
 models=dict(zip(('A','B'),a.clones(ck['weights'])));assert all(c.tensor_hash(x)==base_hash and a.component_hashes(x)==base_parts for x in models.values())
 def load(r):
  x=np.array(Image.open(root/(r['id']+'.png')).convert('RGB'),dtype=np.float32);return torch.from_numpy(x).permute(2,0,1)/255
 b_pool=F.interpolate(torch.stack([load(r) for r in train]),size=64,mode='bilinear',align_corners=False,antialias=True)
 a_pool=b_pool[torch.tensor([i for i,r in enumerate(train) if r['id'] in m['a_train_ids']])].clone();assert len(a_pool)==64 and len(b_pool)==128
 pools={'A':a_pool,'B':b_pool};opts={arm:torch.optim.AdamW(model.parameters(),lr=3e-4,foreach=False) for arm,model in models.items()}
 out=pathlib.Path(z.out);out.mkdir(exist_ok=False);logs=[];exposure={'A':[0]*64,'B':[0]*128};start=time.monotonic()
 print('ORIGIN_VQ_ADAPT_PREFLIGHT_PASS',base_hash,base_parts,res_hash,pal_hash,flush=True)
 for n in range(800):
  if time.monotonic()-start>=420 or time.time()+60>=deadline:break
  i,j,sched=a.pair_batch(n);flip=a.common_flips(n);pair={}
  for arm,ix in [('A',i),('B',j)]:
   x=torch.stack([pools[arm][k].flip(2) if flip[l] else pools[arm][k] for l,k in enumerate(ix)])
   pair[arm]=a.update(models[arm],opts[arm],x)
   for k in ix:exposure[arm][k]+=1
  logs.append(dict(schedule_sha256=sched,**pair))
  if n==0 or (n+1)%100==0:print('ORIGIN_VQ_ADAPT_STEP',n+1,pair,flush=True)
 assert c.tensor_hash(codec)==base_hash and c.tensor_hash(decoder)==res_hash and hashlib.sha256(palette.numpy().tobytes()).hexdigest()==pal_hash
 checkpoints={};parts={};shifts={}
 for arm,model in models.items():
  path=out/f'{arm}-codec-frozen.pt';torch.save(dict(weights=model.state_dict(),palette=palette,steps=len(logs),initial_hash=base_hash,grid=[16,16],K=64,D=16,bits=1536,decoder_sha256=DECODER,parent_codec_sha256=CODEC),path)
  re=v.model(421);re.load_state_dict(torch.load(path,weights_only=True,map_location='cpu')['weights'],strict=True);assert c.tensor_hash(re)==c.tensor_hash(model)
  checkpoints[arm]=c.sha(path);parts[arm]=a.component_hashes(model);shifts[arm]=float((model.codebook.weight.detach()-codec.codebook.weight).square().sum(1).sqrt().mean())
 assert all(sum(x)==len(logs)*4 for x in exposure.values())
 rep=dict(steps_per_arm=len(logs),aggregate_updates=2*len(logs),optimizer_seconds={arm:sum(x[arm]['optimizer_seconds'] for x in logs) for arm in ('A','B')},training_wall_seconds=time.monotonic()-start,parameters=91763,initial_hash=base_hash,initial_component_hashes=base_parts,final_component_hashes=parts,codebook_mean_embedding_l2_shift=shifts,checkpoint_sha256=checkpoints,residual_decoder_tensor_hash=res_hash,palette_hash=pal_hash,exposures_by_sorted_public_train_index=exposure,complete_fixed800=len(logs)==800,dev_evaluated=False,aux_evaluated=False,generated_count=0,logs=logs)
 (out/'adapt-report.json').write_text(json.dumps(rep,indent=2));print('ORIGIN_VQ_ADAPT_FINAL',json.dumps({k:x for k,x in rep.items() if k not in ('logs','exposures_by_sorted_public_train_index')}),flush=True)
 if len(logs)!=800:raise RuntimeError('partial comparison, no evaluation')
 canvas=Image.new('RGB',(800,480),'#151d25');d=ImageDraw.Draw(canvas);d.text((20,15),'Known-input training reconstruction MAE, actual 100-step means',fill='white')
 curves=[[sum(x[arm]['recon_mae'] for x in logs[i:i+100])/len(logs[i:i+100]) for i in range(0,len(logs),100)] for arm in ('A','B')];hi=max(max(v0) for v0 in curves)*1.1
 for curve,col in zip(curves,('#69e7bb','#e6b3ff')):
  pts=[(55+(i+1)*700/8,420-x/hi*350) for i,x in enumerate(curve)];d.line(pts,fill=col,width=3)
  for x,y in pts:d.ellipse((x-3,y-3,x+3,y+3),fill=col)
 d.text((20,450),'A green: old64 / B purple: expanded128; no free generation',fill='white');canvas.save(out/'actual-curves.png')
if __name__=='__main__':main()
