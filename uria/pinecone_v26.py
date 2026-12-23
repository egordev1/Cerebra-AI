"""Narrow experimental original illustrated pinecone mascot study. Real learned diffusion, no reference copy."""
import argparse,json,time,random,resource
from pathlib import Path
from dataclasses import asdict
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
from pinecone_data import make
SEED=266521
def load(path,sha):
 assert sha_file(path)==sha;c=torch.load(path,weights_only=True,map_location='cpu');cfg=dict(c['config']);assert cfg['resolution'] in (128,512);cfg['resolution']=128;assert cfg==asdict(CFG) and c['tokenizer']==TOKENIZER
 m=Uria(CFG);m.load_state_dict(c['weights'],strict=True);assert sum(p.numel() for p in m.parameters())==PARAMS
 return m
def batch(i,split="train"):
 rng=random.Random(SEED+i+{"train":100000,"dev":200000,"audit":300000}[split]);seed=rng.randrange(1<<31)
 if i%10 in (0,1,2,4,5,7,8):
  x,p=make(seed,split,128);typ="cone"
 elif i%10 in (3,9):
  c=sorted(SHAPE_TRAIN)[i%len(SHAPE_TRAIN)];x=draw_shape(c,seed,128);p=native_shape_caption(c,seed,canonical=i%2==0);typ="shape"
 else:
  c=sorted(TRAIN)[i%len(TRAIN)];assert c not in HOLD;x=object_native128(c,seed);p=object_caption(c,seed);typ="object"
 return x[None],tokenize(p)[None],typ
def face_loss(pred,x):
 # All terms supervised by our independently rendered training examples; no inference parser or drawing.
 e=(pred-x).abs().mean(1,keepdim=True);centre=e[:,:,25:104,35:94].mean()
 dx=F.l1_loss(pred[:,:,:,1:]-pred[:,:,:,:-1],x[:,:,:,1:]-x[:,:,:,:-1]);dy=F.l1_loss(pred[:,:,1:,:]-pred[:,:,:-1,:],x[:,:,1:,:]-x[:,:,:-1,:])
 return e.mean()+.85*centre+.35*(dx+dy)+.6*F.l1_loss(F.avg_pool2d(pred,4),F.avg_pool2d(x,4))
def loss(m,p,x,y,typ,g,i):
 bar=schedule(CFG);t=torch.randint(650,1000,(1,),generator=g) if i%3 else torch.randint(200,650,(1,),generator=g);a=bar[t,None,None,None];eps=torch.randn(x.shape,generator=g);z=a.sqrt()*x+(1-a).sqrt()*eps
 if i%17==16:y=torch.zeros_like(y)
 pred=m(z,t,y)
 if typ=="cone":return face_loss(pred,x)
 with torch.no_grad():teacher=p(z,t,y)
 return relative_loss(pred,x)+.8*F.l1_loss(pred,teacher)
@torch.inference_mode()
def dev(m,p,split="dev"):
 m.eval();g=torch.Generator().manual_seed(2607777);vals={"cone":[],"shape":[],"object":[]}
 for i in range(20):
  x,y,k=batch(i,split);vals[k].append(float(loss(m,p,x,y,k,g,i)))
 return {k:sum(v)/len(v) for k,v in vals.items()}
def save(m,fn,step,sha):
 torch.save(dict(format="uria-pixel-ddpm-x0-v26-native128",model="Synthesis Uria V26 cone mascot experimental",weights={k:v.detach().cpu().half() for k,v in m.state_dict().items()},config=asdict(CFG),tokenizer=TOKENIZER,text_pooling="mean",training_steps=step,parent_sha256=sha),fn)
PROBES=[("Дед из шишки",260701),("сосновая шишка с глазами и большими светлыми усами",260701),("покажи старика, сделанного из сосновой шишки",260702),("шишечный дед с усами",260703),("красный треугольник справа",260704),("дерево справа",260705)]
assert all(p.lower() not in [q.lower() for q in __import__('pinecone_data').CAPTIONS] for p,_ in PROBES[:4])
def train(a):
 out=Path(a.out);m=load(a.parent,a.sha);p=load(a.parent,a.sha).eval().requires_grad_(False);g=torch.Generator().manual_seed(SEED);opt=torch.optim.AdamW(m.parameters(),lr=6e-5,foreach=False)
 begin=time.monotonic();seconds=0;count=0;counts={"cone":0,"shape":0,"object":0};losses=[];start_hash=tensor_hash(m)
 base=dev(m,p);history=[dict(step=0,**base)];best=None;score=float("inf");eligible=False
 for i in range(a.steps):
  if i and (seconds>=a.train_seconds or time.monotonic()-begin>=1500):break
  t=time.monotonic();x,y,k=batch(i);counts[k]+=1;m.train();opt.zero_grad(set_to_none=True);l=loss(m,p,x,y,k,g,i);l.backward();gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step();seconds+=time.monotonic()-t;count=i+1;losses.append(float(l.detach()))
  if count%50==0 or count==a.steps:print("URIA_V26",count,a.steps,"loss",sum(losses[-50:])/len(losses[-50:]),"optimizer_loop_sec",seconds,flush=True)
  if count%300==0:
   d=dev(m,p);history.append(dict(step=count,**d));ok=d["shape"]<=base["shape"]*1.3 and d["object"]<=base["object"]*1.3;v=d["cone"]+(0 if ok else 10)
   if v<score:score=v;best=count;eligible=ok;save(m,out/"uria-v26-best-fp16.pt",count,a.sha)
 assert count and start_hash!=tensor_hash(m)
 final=out/"uria-v26-final-fp16.pt";save(m,final,count,a.sha)
 if history[-1]["step"]!=count:
  d=dev(m,p);history.append(dict(step=count,**d));ok=d["shape"]<=base["shape"]*1.3 and d["object"]<=base["object"]*1.3;v=d["cone"]+(0 if ok else 10)
  if v<score:score=v;best=count;eligible=ok;save(m,out/"uria-v26-best-fp16.pt",count,a.sha)
 assert best
 b=out/"uria-v26-best-fp16.pt";selected=next(x for x in history if x["step"]==best)
 report=dict(model="Uria V26 cone mascot illustrative experiment",training_steps=count,train_seconds=seconds,train_and_dev_wall_seconds=time.monotonic()-begin,parameters=PARAMS,counts=counts,parent_checkpoint_sha256=a.sha,saved_checkpoint_sha256=sha_file(b),final_checkpoint_sha256=sha_file(final),selected_dev_step=best,selected_eligible=eligible and selected["cone"]<base["cone"],dev=history,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,limitations="Procedural independent illustrative drawings, not photos, no user's reference, dev is denoising loss only, not semantic proof.")
 (out/"training-complete.json").write_text(json.dumps(report,ensure_ascii=False,indent=2));print("URIA_V26_TRAIN_COMPLETE",json.dumps(report,ensure_ascii=False),flush=True)
def evaluate(a):
 out=Path(a.out);r=json.loads((out/"training-complete.json").read_text());p=load(a.parent,a.sha);m=load(out/"uria-v26-best-fp16.pt",r["saved_checkpoint_sha256"]);rows=[];start=time.monotonic()
 for i,(prompt,seed) in enumerate(PROBES):
  row=dict(prompt=prompt,seed=seed,steps=16,kind="cone" if i<4 else "replay")
  for name,model in (("before",p),("after",m)):
   t=time.monotonic();im=to_png(sample(model,prompt,seed,16)[0]);assert im.size==(128,128);fn=f"{name}-{i:02}.png";im.save(out/fn);row[name]=fn;row[name+"_seconds"]=time.monotonic()-t
  rows.append(row);print("URIA_V26_SAMPLE",json.dumps(row,ensure_ascii=False),flush=True)
 r.update(total_seconds=r["train_and_dev_wall_seconds"]+time.monotonic()-start,eval_seconds=time.monotonic()-start,generation_samples=rows,audit_denoise_before=dev(p,p,"audit"),audit_denoise_after=dev(m,p,"audit"))
 (out/"report.json").write_text(json.dumps(r,ensure_ascii=False,indent=2));print("URIA_V26_FINAL",json.dumps(r,ensure_ascii=False),flush=True)
def main():
 p=argparse.ArgumentParser();p.add_argument("--parent",required=True);p.add_argument("--sha",required=True);p.add_argument("--out",required=True);p.add_argument("--steps",type=int,default=1500);p.add_argument("--train-seconds",type=int,default=1050);p.add_argument("--threads",type=int,default=4);p.add_argument("--train-only",action="store_true");p.add_argument("--evaluate-only",action="store_true");p.add_argument("--smoke",action="store_true");a=p.parse_args();assert 1<=a.steps<=1500 and 1<=a.threads<=4 and 1<=a.train_seconds<=1050;torch.set_num_threads(a.threads);Path(a.out).mkdir(parents=True,exist_ok=True)
 if a.smoke:
  m=load(a.parent,a.sha);p=load(a.parent,a.sha).eval().requires_grad_(False);opt=torch.optim.AdamW(m.parameters(),lr=6e-5);g=torch.Generator().manual_seed(SEED);sh=tensor_hash(m)
  for i in (0,3,6):
   x,y,k=batch(i);m.train();t=time.monotonic();opt.zero_grad();l=loss(m,p,x,y,k,g,i);l.backward();gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);assert gn>0;opt.step();print("V26_SMOKE",k,float(l.detach()),float(gn),time.monotonic()-t,flush=True)
  assert sh!=tensor_hash(m);im=to_png(sample(m,"Дед из шишки",260701,4)[0]);assert im.size==(128,128);im.save(Path(a.out)/"smoke-actual.png");print("V26_SMOKE_OK",PARAMS,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
 elif a.train_only:train(a)
 elif a.evaluate_only:evaluate(a)
 else:raise ValueError("choose mode")
if __name__=="__main__":main()
