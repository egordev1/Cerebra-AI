"""Stage1 codec feasibility only; no prior/no text generation."""
import argparse,pathlib,json,random,time,torch,numpy as np
from PIL import Image,ImageDraw
from torch.nn import functional as F
import vq_core as v
import scratch_core as c
import runner_io as rio
import diversity_core as f
MANIFEST='18610771e55115106f583bbdc5930e5de60f945da22f403bb71d95574e4ea94c'
OLD='8f52d51ad1462a5de10823d2b0abf286afa1a6499a0868b7044ebf0e9a071db4'
DECODER='359e285e680318ed7d084399f36cf7afb90593bfc013e6998e72d1f36bbaed12'
def metrics(y,x):
 mse=float(F.mse_loss(y,x));psnr=-10*np.log10(max(mse,1e-12))
 g=torch.arange(11,dtype=y.dtype)-5;g=torch.exp(-g.square()/(2*1.5**2));g=g/g.sum();w=(g[:,None]*g[None,:])[None,None].repeat(3,1,1,1)
 conv=lambda z:F.conv2d(z,w,groups=3)
 a,b=conv(y),conv(x);aa=conv(y*y)-a*a;bb=conv(x*x)-b*b;ab=conv(y*x)-a*b
 ss=float((((2*a*b+.01**2)*(2*ab+.03**2))/((a*a+b*b+.01**2)*(aa+bb+.03**2))).mean())
 mask=x.amin(1,keepdim=True)<.90;err=(y-x).abs()
 return dict(psnr_db=float(psnr),ssim=ss,edge_mae=float(c.edge(y,x)),fg_mae=float(err[mask.expand_as(err)].mean()) if mask.any() else None,bg_mae=float(err[(~mask).expand_as(err)].mean()) if (~mask).any() else None)
def main():
 p=argparse.ArgumentParser()
 for k in ('manifest','old-manifest','data','decoder','out'):p.add_argument('--'+k,required=True)
 z=p.parse_args();assert torch.__version__.startswith('2.4.1')
 assert c.sha(pathlib.Path(z.manifest))==MANIFEST and c.sha(pathlib.Path(z.old_manifest))==OLD and c.sha(pathlib.Path(z.decoder))==DECODER
 m=json.load(open(z.manifest));rio.validate_public(m);rows=m['rows'];f.validate_expansion(json.load(open(z.old_manifest))['rows'],rows,m['private_final_gate'])
 root=pathlib.Path(z.data);classes=('chair','lamp');assert tuple(m['classes'])==classes
 for r in rows:assert c.sha(c.valid_path(root,r['id']+'.png'))==r['normalized_sha256']
 torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
 def load(r):
  x=np.array(Image.open(root/(r['id']+'.png')).convert('RGB'),dtype=np.float32);return torch.from_numpy(x).permute(2,0,1)/255
 def down(x):return F.interpolate(x,size=64,mode='bilinear',align_corners=False,antialias=True)
 train=[down(torch.stack([load(r) for r in sorted(rows,key=lambda r:r['id']) if r['split']=='train' and r['category']==cl])) for cl in classes]
 assert [len(x) for x in train]==[24,24];alltrain=torch.cat(train)
 model=v.model(421);v.init_codebook(model,alltrain);initial=c.tensor_hash(model)
 palette=v.palette(alltrain)
 decoder=c.freeze_decoder(c.UriaResidualAE());decoder.load_state_dict(torch.load(z.decoder,map_location='cpu',weights_only=True)['weights'],strict=True);frozen=c.tensor_hash(decoder)
 opt=torch.optim.AdamW(model.parameters(),lr=3e-4,foreach=False);out=pathlib.Path(z.out);out.mkdir(exist_ok=False);logs=[];start=time.monotonic()
 print('ORIGIN_VQ_PREFLIGHT_PASS',sum(x.numel() for x in model.parameters()),initial,v.BITS,flush=True)
 for n in range(800):
  if time.monotonic()-start>=420:break
  i,j,flip0,flip1=v.batch(n,24,24);x=torch.stack([train[0][i].flip(2) if flip0 else train[0][i],train[1][j].flip(2) if flip1 else train[1][j]])
  st=time.perf_counter();opt.zero_grad(set_to_none=True);o=model(x);loss=v.objective(o,x);assert torch.isfinite(loss);loss.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);assert float(gn)>0;opt.step()
  logs.append(dict(loss=float(loss.detach()),recon_mae=float(F.l1_loss(o['pred'].detach(),x)),grad_norm=float(gn),optimizer_seconds=time.perf_counter()-st))
  if n==0 or (n+1)%100==0:print('ORIGIN_VQ_STEP',n+1,logs[-1],flush=True)
 path=out/'codec-frozen.pt';torch.save(dict(weights=model.state_dict(),palette=palette,steps=len(logs),initial_hash=initial,grid=[16,16],K=v.K,D=v.D,bits=v.BITS,decoder_sha256=DECODER),path)
 re=v.model(421);re.load_state_dict(torch.load(path,weights_only=True,map_location='cpu')['weights'],strict=True);assert c.tensor_hash(re)==c.tensor_hash(model);model.eval().requires_grad_(False)
 rep=dict(steps=len(logs),optimizer_seconds=sum(x['optimizer_seconds'] for x in logs),training_wall_seconds=time.monotonic()-start,parameters=sum(x.numel() for x in model.parameters()),initial_hash=initial,checkpoint_sha256=c.sha(path),decoder_tensor_hash=frozen,latent_bits=v.BITS,logs=logs)
 (out/'codec-report.json').write_text(json.dumps(rep,indent=2));print('ORIGIN_VQ_TRAIN_FINAL',rep['steps'],rep['optimizer_seconds'],flush=True)
 if len(logs)!=800:raise RuntimeError('partial codec, no evaluation')
 @torch.inference_mode()
 def evaluate():
  trainids=torch.cat([model(x)['ids'] for x in alltrain.split(4)]);dev_ids=[];dev_by_class={cl:[] for cl in classes};rec=[];images=[];key=[]
  def up(x):return decoder.decode(F.pixel_unshuffle(x,2))
  for cl in classes:
   rr=sorted([r for r in rows if r['split']=='dev' and r['category']==cl],key=lambda r:r['id']);assert len(rr)==8
   for idx,r in enumerate(rr):
    x=load(r)[None];lo=down(x);o=model(lo);dev_ids.append(o['ids']);dev_by_class[cl].append(o['ids']);_,pal=v.palette_reconstruct(lo,palette)
    for arm,pred in [('VQ',o['pred']),('Palette',pal)]:
     y=up(pred);assert torch.isfinite(y).all();met=metrics(y,x);rec.append(dict(arm=arm,cl=cl,index=idx,**met))
     im=Image.fromarray((y[0].permute(1,2,0).clamp(0,1)*255).round().to(torch.uint8).numpy(),'RGB');fn=f'{arm}-{cl}-{idx}.png';im.save(out/fn);images.append(im);key.append(dict(arm=arm,cl=cl,index=idx,file=fn,sha256=c.sha(out/fn)))
  order=list(range(32));random.Random(88357).shuffle(order);blind=[]
  for j in range(0,32,8):
   sheet=Image.new('RGB',(4*148,2*156),'#131922');d=ImageDraw.Draw(sheet)
   for h,i in enumerate(order[j:j+8]):
    x=h%4*148+10;y=h//4*156+4;sheet.paste(images[i],(x,y));d.text((x,y+130),f'ID {j+h+1:02}',fill='white');blind.append(dict(id=j+h+1,**key[i]))
   sheet.save(out/f'blind-reconstruction-{j//8+1}.png')
  (out/'blind-key.json').write_text(json.dumps(blind))
  occ={'train':v.occupancy(trainids),'dev':v.occupancy(torch.cat(dev_ids))}
  avg={a:{metric:float(np.mean([r[metric] for r in rec if r['arm']==a and r[metric] is not None])) for metric in ('psnr_db','ssim','edge_mae','fg_mae','bg_mae')} for a in ('VQ','Palette')}
  passed=all(v.occupancy_pass(x) for x in occ.values()) and avg['VQ']['psnr_db']>=avg['Palette']['psnr_db']+1 and avg['VQ']['ssim']>=avg['Palette']['ssim'] and avg['VQ']['edge_mae']<=1.10*avg['Palette']['edge_mae']
  class_diagnostics={cl:dict(train=v.grid_diagnostic(trainids[i*24:(i+1)*24]),dev=v.grid_diagnostic(torch.cat(dev_by_class[cl])),metrics={arm:{k:float(np.mean([r[k] for r in rec if r['arm']==arm and r['cl']==cl])) for k in ('psnr_db','ssim')} for arm in ('VQ','Palette')}) for i,cl in enumerate(classes)}
  return rec,occ,avg,passed,class_diagnostics
 rec,occ,avg,passed,class_diagnostics=evaluate();assert c.tensor_hash(decoder)==frozen
 rep.update(dev_reconstruction_metrics=rec,occupancy=occ,macro=avg,class_diagnostics=class_diagnostics,numeric_gate_pass=bool(passed),independent_visual_pending=True,prior_trained=False)
 (out/'codec-report.json').write_text(json.dumps(rep,indent=2))
 credits=[{k:r[k] for k in ('source_url','license','license_url','credit','crop_box','split')} for r in rows];(out/'public-attribution.json').write_text(json.dumps(dict(sources=credits,modification='Known DEV reconstruction only, not text generation; 128 registered aspect pad downsampled64; no raw originals in artifact.'),indent=2))
 canvas=Image.new('RGB',(800,480),'#151d25');d=ImageDraw.Draw(canvas);d.text((20,15),'Known-input VQ codec reconstruction MAE; 100-step means',fill='white')
 curve=[sum(x['recon_mae'] for x in logs[i:i+100])/len(logs[i:i+100]) for i in range(0,len(logs),100)];hi=max(curve)*1.1;pts=[(55+(i+1)*700/8,420-x/hi*350) for i,x in enumerate(curve)];d.line(pts,fill='#69e7bb',width=3)
 for x,y in pts:d.ellipse((x-3,y-3,x+3,y+3),fill='#69e7bb')
 canvas.save(out/'actual-curves.png')
 print('ORIGIN_VQ_FINAL',json.dumps({k:x for k,x in rep.items() if k not in ('logs','dev_reconstruction_metrics')}),flush=True)
if __name__=='__main__':main()
