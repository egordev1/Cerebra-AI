"""Own Synthesis Uria native128 broad photo adaptation. No external model or canned output."""
import argparse,hashlib,json,random,time,resource,urllib.request,concurrent.futures,io
from pathlib import Path
from collections import defaultdict
from dataclasses import asdict
from PIL import Image,ImageOps
import numpy as np
import torch
from torch.nn import functional as F
from native128_v20 import CFG,PARAMS,relative_loss,object_native128
from native512_v25 import sample
from uria import Uria,schedule
from train import tensor_hash,to_png
from scene_v4 import TOKENIZER,tokenize
from shapes import TRAIN as SHAPE_TRAIN,draw as draw_shape
from objects_v6 import TRAIN,HOLD,caption as object_caption
from attention_v19 import native_shape_caption
from conditional_v2 import sha_file
SEED=273521
UA="CerebraAI research dataset (https://github.com/egordev1/Cerebra-AI)"
def load(path,sha):
 assert sha_file(path)==sha;c=torch.load(path,weights_only=True,map_location='cpu');assert c['config']==asdict(CFG) and c['tokenizer']==TOKENIZER
 m=Uria(CFG);m.load_state_dict(c['weights'],strict=True);assert sum(p.numel() for p in m.parameters())==PARAMS
 return m
def manifest(path):
 rows=json.loads(Path(path).read_text())['rows'];assert len(rows)>=70 and len({r['id'] for r in rows})==len(rows) and len({r['sha256'] for r in rows})==len(rows)
 assert len({r['key'] for r in rows})>=9
 groups={s:{r['group'] for r in rows if r['split']==s} for s in ('train','dev','audit')}
 assert not groups['train']&groups['dev'] and not groups['train']&groups['audit'] and not groups['dev']&groups['audit']
 assert all(sum(r['split']==s for r in rows)>=8 for s in groups)
 return rows
def fetch(rows,folder):
 folder.mkdir(parents=True,exist_ok=True)
 def one(r):
  dst=folder/(r['id']+'.png')
  if dst.exists():assert Image.open(dst).size==(128,128);return
  for attempt in range(3):
   try:
    req=urllib.request.Request(r['thumb_url'],headers={'User-Agent':UA,'Accept':'*/*'})
    with urllib.request.urlopen(req,timeout=30) as response:raw=response.read(2_500_001)
    assert hashlib.sha256(raw).hexdigest()==r['sha256']
    im=ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert('RGB');im=ImageOps.fit(im,(128,128),Image.Resampling.LANCZOS,centering=(.5,.5));im.save(dst)
    assert hashlib.sha256(dst.read_bytes()).hexdigest()==r['normalized_sha256']
    return
   except Exception as exc:
    if dst.exists():dst.unlink()
    if attempt==2:raise RuntimeError('Exact public photo unavailable: '+r['id']) from exc
    time.sleep(1+attempt)
 with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:list(ex.map(one,rows))
 print('V27_PHOTOS_VERIFIED',len(rows),len(list(folder.glob('*.png'))),flush=True)
def data(rows,folder,split):
 out=defaultdict(list)
 for r in rows:
  if r['split']!=split:continue
  p=folder/(r['id']+'.png');assert hashlib.sha256(p.read_bytes()).hexdigest()==r['normalized_sha256']
  im=Image.open(p).convert('RGB');assert im.size==(128,128);out[r['key']].append((r,torch.from_numpy(np.asarray(im,dtype=np.float32).copy()).permute(2,0,1)/127.5-1))
 return dict(out)
def batch(i,pool,split='train'):
 rng=random.Random(SEED+i+{'train':0,'dev':1000000,'audit':2000000}[split])
 if i%10 in (0,1,2,4,5,7,8):
  keys=sorted(pool);k=keys[(i//10*7+(0,1,2,4,5,7,8).index(i%10))%len(keys)]
  r,x=pool[k][rng.randrange(len(pool[k]))];x=x.clone()
  if split=='train':
   if rng.random()<.5:x=x.flip(2)
   # Minor photometric augmentation, no new originals counted.
   x=(x*rng.uniform(.93,1.06)+rng.uniform(-.025,.025)).clamp(-1,1)
  name=r['caption'].split(': ',1)[-1]
  prompt=rng.choice(('фотография: '+name,'реальное фото: '+name,'цветная фотография: '+name,'снимок: '+name)) if split=='train' else 'изображение на фотографии: '+name
  return x[None],tokenize(prompt)[None],'photo',r['id']
 if i%10 in (3,9):
  c=sorted(SHAPE_TRAIN)[i%len(SHAPE_TRAIN)];x=draw_shape(c,SEED+i+1000,128);prompt=native_shape_caption(c,SEED+i,canonical=i%2==0);k='shape'
 else:
  c=sorted(TRAIN)[i%len(TRAIN)];assert c not in HOLD;x=object_native128(c,SEED+i+2000);prompt=object_caption(c,SEED+i);k='object'
 return x[None],tokenize(prompt)[None],k,None
def objective(m,p,x,y,k,g,i):
 t=torch.randint(550,1000,(1,),generator=g) if i%3 else torch.randint(100,550,(1,),generator=g)
 a=schedule(CFG)[t,None,None,None];eps=torch.randn(x.shape,generator=g);z=a.sqrt()*x+(1-a).sqrt()*eps
 if i%17==16:y=torch.zeros_like(y)
 pred=m(z,t,y)
 if k=='photo':
  # Learn directly from real RGB pixels, coarse composition and local structures from exact source target.
  dx=F.l1_loss(pred[:,:,:,1:]-pred[:,:,:,:-1],x[:,:,:,1:]-x[:,:,:,:-1]);dy=F.l1_loss(pred[:,:,1:,:]-pred[:,:,:-1,:],x[:,:,1:,:]-x[:,:,:-1,:])
  return F.l1_loss(pred,x)+.7*F.l1_loss(F.avg_pool2d(pred,4),F.avg_pool2d(x,4))+.35*(dx+dy)
 with torch.no_grad():ref=p(z,t,y)
 return relative_loss(pred,x)+.8*F.l1_loss(pred,ref)
@torch.inference_mode()
def dev(m,p,pool,split):
 m.eval();g=torch.Generator().manual_seed(SEED+77);v=defaultdict(list)
 for i in range(30):
  x,y,k,_=batch(i,pool,split);v[k].append(float(objective(m,p,x,y,k,g,i)))
 return {k:sum(vv)/len(vv) for k,vv in v.items()}
def save(m,fn,step,sha):
 torch.save(dict(format='uria-pixel-ddpm-x0-v27-native128',model='Synthesis Uria V27 broad real photo experiment',config=asdict(CFG),tokenizer=TOKENIZER,text_pooling='mean',weights={k:v.detach().cpu().half() for k,v in m.state_dict().items()},training_steps=step,parent_sha256=sha),fn)
def train(a,rows):
 folder=Path(a.data);out=Path(a.out);pool=data(rows,folder,'train');dpool=data(rows,folder,'dev');m=load(a.parent,a.sha);p=load(a.parent,a.sha).eval().requires_grad_(False);g=torch.Generator().manual_seed(SEED);opt=torch.optim.AdamW(m.parameters(),lr=5e-5,foreach=False)
 base=dev(m,p,dpool,'dev');history=[dict(step=0,**base)];seconds=0;start=time.monotonic();best=None;bestscore=float('inf');count=0;eligible=False;ls=[];counts={'photo':0,'shape':0,'object':0};seen=set();start_hash=tensor_hash(m)
 for i in range(a.steps):
  if i and (seconds>=a.train_seconds or time.monotonic()-start>=1350):break
  x,y,k,rid=batch(i,pool);counts[k]+=1
  if rid:seen.add(rid)
  m.train();t=time.monotonic();opt.zero_grad(set_to_none=True);l=objective(m,p,x,y,k,g,i);l.backward();gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step();seconds+=time.monotonic()-t;ls.append(float(l.detach()));count=i+1
  if count%100==0 or count==a.steps:print('URIA_V27',count,a.steps,'loss',sum(ls[-100:])/len(ls[-100:]),'optimizer_loop_sec',seconds,flush=True)
  if count%300==0:
   d=dev(m,p,dpool,'dev');history.append(dict(step=count,**d));ok=d['shape']<=base['shape']*1.3 and d['object']<=base['object']*1.3;v=d['photo']+(0 if ok else 10)
   if v<bestscore:bestscore=v;best=count;eligible=ok;save(m,out/'uria-v27-best-fp16.pt',count,a.sha)
 assert count and tensor_hash(m)!=start_hash
 final=out/'uria-v27-final-fp16.pt';save(m,final,count,a.sha)
 if history[-1]['step']!=count:
  d=dev(m,p,dpool,'dev');history.append(dict(step=count,**d));ok=d['shape']<=base['shape']*1.3 and d['object']<=base['object']*1.3;v=d['photo']+(0 if ok else 10)
  if v<bestscore:bestscore=v;best=count;eligible=ok;save(m,out/'uria-v27-best-fp16.pt',count,a.sha)
 assert best
 report=dict(model='Uria V27 broad real photo experimental',parameters=PARAMS,training_steps=count,train_seconds=seconds,train_and_dev_wall_seconds=time.monotonic()-start,counts=counts,unique_photo_ids_seen=len(seen),dataset_total=len(rows),dataset_counts={s:sum(r['split']==s for r in rows) for s in ('train','dev','audit')},manifest_sha256=sha_file(a.manifest),parent_checkpoint_sha256=a.sha,saved_checkpoint_sha256=sha_file(out/'uria-v27-best-fp16.pt'),final_checkpoint_sha256=sha_file(final),selected_dev_step=best,selected_eligible=eligible and next(x['photo'] for x in history if x['step']==best)<base['photo'],development=history,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,limitations='Per-file Commons metadata/author; true photo targets at native128; denoise loss not proof of photorealism, no deployment.')
 (out/'training-complete.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print('URIA_V27_TRAIN_COMPLETE',json.dumps(report,ensure_ascii=False),flush=True)
def evaluate(a,rows):
 out=Path(a.out);r=json.load(open(out/'training-complete.json'));p=load(a.parent,a.sha);m=load(out/'uria-v27-best-fp16.pt',r['saved_checkpoint_sha256']);apool=data(rows,Path(a.data),'audit');start=time.monotonic()
 # Distinct free phrasing, heldout seeds and categories actually present.
 names={x['key']:x['caption'].split(': ',1)[-1] for x in rows};preferred=['chair','cup','bicycle','cat','flower','mountain','pinecone','food','house','tree','lake','car']
 keys=[k for k in preferred if k in names][:8];probes=[('покажи настоящую фотографию: '+names[k],270701+i,k) for i,k in enumerate(keys)]
 probes += [('красный треугольник справа',270799,'replay'),('дерево справа',270800,'replay')]
 results=[]
 for i,(prompt,seed,k) in enumerate(probes):
  item=dict(prompt=prompt,seed=seed,key=k,steps=16)
  for tag,model in (('before',p),('after',m)):
   t=time.monotonic();img=to_png(sample(model,prompt,seed,16)[0]);assert img.size==(128,128);fn=f'{tag}-{i:02}.png';img.save(out/fn);item[tag]=fn;item[tag+'_seconds']=time.monotonic()-t
  results.append(item);print('URIA_V27_SAMPLE',json.dumps(item,ensure_ascii=False),flush=True)
 r.update(generation_samples=results,audit_denoise_before=dev(p,p,apool,'audit'),audit_denoise_after=dev(m,p,apool,'audit'));r.update(eval_seconds=time.monotonic()-start,total_seconds=r['train_and_dev_wall_seconds']+time.monotonic()-start)
 (out/'report.json').write_text(json.dumps(r,ensure_ascii=False,indent=2));print('URIA_V27_FINAL',json.dumps(r,ensure_ascii=False),flush=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--data',required=True);p.add_argument('--parent',required=True);p.add_argument('--sha',required=True);p.add_argument('--out',required=True);p.add_argument('--threads',type=int,default=4);p.add_argument('--steps',type=int,default=1500);p.add_argument('--train-seconds',type=int,default=1050);p.add_argument('--fetch',action='store_true');p.add_argument('--train-only',action='store_true');p.add_argument('--evaluate-only',action='store_true');p.add_argument('--smoke',action='store_true');a=p.parse_args();assert 1<=a.threads<=4 and 1<=a.steps<=1500 and 1<=a.train_seconds<=1050;torch.set_num_threads(a.threads);rows=manifest(a.manifest);Path(a.out).mkdir(parents=True,exist_ok=True)
 if a.fetch:fetch(rows,Path(a.data))
 if a.train_only:train(a,rows)
 elif a.evaluate_only:evaluate(a,rows)
 elif a.smoke:
  m=load(a.parent,a.sha);p=load(a.parent,a.sha).eval().requires_grad_(False);pool=data(rows,Path(a.data),'train');g=torch.Generator().manual_seed(SEED);opt=torch.optim.AdamW(m.parameters(),lr=5e-5);sh=tensor_hash(m)
  for i in (0,3,6):
   x,y,k,rid=batch(i,pool);m.train();t=time.monotonic();opt.zero_grad();l=objective(m,p,x,y,k,g,i);l.backward();gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);assert gn>0;opt.step();print('V27_SMOKE',k,rid,float(l.detach()),float(gn),time.monotonic()-t,flush=True)
  assert sh!=tensor_hash(m);im=to_png(sample(m,'фото: кружка',270701,4)[0]);assert im.size==(128,128);im.save(Path(a.out)/'smoke-actual.png');print('V27_SMOKE_OK',PARAMS,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
if __name__=='__main__':main()
