"""Frozen VQ codec NEW chair-only DEV generalization check. No optimizer or text generation."""
import argparse,pathlib,json,random,time,hashlib,torch,numpy as np
from PIL import Image,ImageDraw
from torch.nn import functional as F
import vq_core as v
from vq_train import metrics
import scratch_core as c
import runner_io as rio
OLD_PUBLIC='18610771e55115106f583bbdc5930e5de60f945da22f403bb71d95574e4ea94c'
CODEC='0b15193de9b4197d8a6fc98e133ff09ade846cab5a739452f0f2cc9a9b65c6ab'
DECODER='359e285e680318ed7d084399f36cf7afb90593bfc013e6998e72d1f36bbaed12'
def validate(m,old):
 if set(m)!={'rows','classes','subtypes','exclusion_gate'} or m['classes']!=['chair']:raise ValueError('schema/classes')
 rows=m['rows'];sub=m['subtypes'];gate=m['exclusion_gate']
 if len(rows)!=12 or set(sub)!={r['id'] for r in rows}:raise ValueError('exact 12 rows/subtypes')
 if set(gate)!={'verified','registry_sha256','old_private_groups_excluded','new_final_groups_excluded','new_train_groups_excluded'} or not all(gate[k] is True for k in ('verified','old_private_groups_excluded','new_final_groups_excluded','new_train_groups_excluded')) or not rio.HEX.fullmatch(gate['registry_sha256']):raise ValueError('offline exclusion gate')
 for r in rows:
  rio.check_row(r)
  if r['split']!='dev' or r['category'] not in m['classes'] or not rio.spin_path_allowed(r['allowed_path']) or r['normalization']!='aspect_pad_114_v1':raise ValueError('DEV-only ABO reviewed source')
  if sub[r['id']]!='chair':raise ValueError('subtype')
 if sum(r['source_bytes'] for r in rows)>200*1024*1024:raise ValueError('source cap')
 for key in ('id','group','source_sha256','normalized_sha256','source_url'):
  vals={r[key] for r in rows}
  if len(vals)!=12 or vals&{r[key] for r in old}:raise ValueError('duplicate/old overlap '+key)
 if any(sum(r['category']==cl for r in rows)!=12 for cl in m['classes']):raise ValueError('class counts')
 return True
def reconstruction_key(arm,cl,subtype,index,sha):
 return dict(file=f'{arm}-{cl}-{index}.png',cl=cl,arm=arm,subtype=subtype,index=index,sha256=sha)
def blind_order(n):
 if n!=24:raise ValueError('expect 12 reconstructions per arm')
 order=list(range(n));random.Random(88393).shuffle(order)
 return [order[j:j+8] for j in range(0,n,8)]
def numeric_gate(a,b,occ):
 return v.occupancy_pass(occ) and a['psnr_db']>=b['psnr_db']+1 and a['ssim']>=b['ssim'] and a['edge_mae']<=1.10*b['edge_mae']
@torch.inference_mode()
def reconstruct(codec,decoder,palette,x):
 if tuple(x.shape[1:])!=(3,128,128):raise ValueError('shape')
 lo=F.interpolate(x,size=64,mode='bilinear',align_corners=False,antialias=True);o=codec(lo);_,pal=v.palette_reconstruct(lo,palette)
 up=lambda y:decoder.decode(F.pixel_unshuffle(y,2))
 a,b=up(o['pred']),up(pal)
 if not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError('nonfinite reconstruction')
 return dict(VQ=a,Palette=b,ids=o['ids'])
def main():
 ap=argparse.ArgumentParser()
 for k in ('manifest','expected-sha','old-public','data','out'):ap.add_argument('--'+k,required=True)
 ap.add_argument('--fetch-only',action='store_true');ap.add_argument('--codec');ap.add_argument('--decoder');z=ap.parse_args()
 assert c.sha(pathlib.Path(z.manifest))==z.expected_sha and c.sha(pathlib.Path(z.old_public))==OLD_PUBLIC
 m=json.load(open(z.manifest));old=json.load(open(z.old_public))['rows'];validate(m,old)
 root=pathlib.Path(z.data)
 if z.fetch_only:
  root.mkdir(exist_ok=False);rio.fetch_all(m['rows'],root);print('ORIGIN_CODEC_CHAIR_NEW_DEV_SOURCE_PASS',len(m['rows']),flush=True);return
 assert torch.__version__.startswith('2.4.1') and z.codec and z.decoder
 assert c.sha(pathlib.Path(z.codec))==CODEC and c.sha(pathlib.Path(z.decoder))==DECODER
 for r in m['rows']:assert c.sha(c.valid_path(root,r['id']+'.png'))==r['normalized_sha256']
 torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
 codec=v.model(421);ck=torch.load(z.codec,weights_only=True,map_location='cpu')
 assert ck['steps']==800 and ck['grid']==[16,16] and ck['K']==64 and ck['D']==16 and ck['bits']==1536 and ck['decoder_sha256']==DECODER
 codec.load_state_dict(ck['weights'],strict=True);codec.eval().requires_grad_(False);pal=ck['palette'];assert tuple(pal.shape)==(64,3) and torch.isfinite(pal).all() and (pal>=0).all() and (pal<=1).all()
 decoder=c.freeze_decoder(c.UriaResidualAE());decoder.load_state_dict(torch.load(z.decoder,weights_only=True,map_location='cpu')['weights'],strict=True)
 frozen=(c.tensor_hash(codec),c.tensor_hash(decoder),hashlib.sha256(pal.numpy().tobytes()).hexdigest());assert not any(p.requires_grad for module in (codec,decoder) for p in module.parameters())
 out=pathlib.Path(z.out);out.mkdir(exist_ok=False);start=time.monotonic();rec=[];allids=[];imgs=[];keys=[]
 # Only NEW DEV. No train images or source grids materialized; outputs are explicitly reconstructions.
 for cl in m['classes']:
  for idx,r in enumerate(sorted([r for r in m['rows'] if r['category']==cl],key=lambda r:r['id'])):
   x=torch.from_numpy(np.array(Image.open(root/(r['id']+'.png')).convert('RGB'),dtype=np.float32)).permute(2,0,1)[None]/255
   o=reconstruct(codec,decoder,pal,x);allids.append((cl,m['subtypes'][r['id']],o['ids']))
   for arm in ('VQ','Palette'):
    y=o[arm];rec.append(dict(arm=arm,cl=cl,subtype=m['subtypes'][r['id']],index=idx,**metrics(y,x)))
    im=Image.fromarray((y[0].permute(1,2,0).clamp(0,1)*255).round().to(torch.uint8).numpy(),'RGB');fn=f'{arm}-{cl}-{idx}.png';im.save(out/fn);imgs.append(im);keys.append(reconstruction_key(arm,cl,m['subtypes'][r['id']],idx,c.sha(out/fn)))
 assert frozen==(c.tensor_hash(codec),c.tensor_hash(decoder),hashlib.sha256(pal.numpy().tobytes()).hexdigest())
 def agg(rr):
  a={}
  for k in ('psnr_db','ssim','edge_mae','fg_mae','bg_mae'):
   vals=[r[k] for r in rr if r[k] is not None];a[k]=float(np.mean(vals)) if vals else None
  return a
 occ=v.grid_diagnostic(torch.cat([x[2] for x in allids]));macro={a:agg([x for x in rec if x['arm']==a]) for a in ('VQ','Palette')}
 by_sub={s:dict(occupancy=v.grid_diagnostic(torch.cat([x[2] for x in allids if x[1]==s])),metrics={a:agg([r for r in rec if r['subtype']==s and r['arm']==a]) for a in ('VQ','Palette')}) for s in ('chair',)}
 by_class={cl:dict(occupancy=v.grid_diagnostic(torch.cat([x[2] for x in allids if x[0]==cl])),metrics={a:agg([r for r in rec if r['cl']==cl and r['arm']==a]) for a in ('VQ','Palette')}) for cl in ('chair',)}
 blind=[]
 for group,indices in enumerate(blind_order(len(imgs))):
  j=group*8
  sheet=Image.new('RGB',(4*148,2*172),'#131922');d=ImageDraw.Draw(sheet)
  for h,idx in enumerate(indices):
   x=h%4*148+10;y=h//4*172+4;sheet.paste(imgs[idx],(x,y));d.text((x,y+130),f'ID {j+h+1:02}',fill='white');d.text((x,y+145),'Reconstruction',fill='white');blind.append(dict(id=j+h+1,**keys[idx]))
  sheet.save(out/f'blind-reconstruction-{j//8+1}.png')
 (out/'blind-key.json').write_text(json.dumps(blind))
 rep=dict(optimizer_updates=0,inference_only=True,known_input_reconstruction=True,source_count=12,codec_sha256=CODEC,decoder_sha256=DECODER,frozen_hashes=frozen,latent_bits=1536,wall_seconds=time.monotonic()-start,occupancy=occ,macro=macro,by_class=by_class,by_subtype=by_sub,new_dev_numeric_gate_pass=bool(numeric_gate(macro['VQ'],macro['Palette'],occ)),blind_visual_pending=True)
 (out/'codec-generalization-report.json').write_text(json.dumps(rep,indent=2))
 credits=[{k:r[k] for k in ('source_url','license','license_url','credit','crop_box','split')} for r in m['rows']];(out/'public-attribution.json').write_text(json.dumps(dict(sources=credits,modification='NEW DEV known-input reconstructions only, not text generation; full frame aspect pad128, RGB64 codec/palette.'),indent=2))
 print('ORIGIN_CODEC_CHAIR_NEW_DEV_FINAL',json.dumps(rep),flush=True)
if __name__=='__main__':main()
