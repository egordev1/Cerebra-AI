"""Native64 V5 continuation. Learned free text from V4, shape rehearsal and single-object curriculum."""
import argparse,json,time,random,resource
from dataclasses import asdict
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import torch
from torch.nn import functional as F
from uria import Uria,schedule
from native64 import CFG,PARAMS,sample
from scene_v4 import TOKENIZER,tokenize,TRAIN as SCENE_TRAIN,scene,caption as scene_caption,shape_caption
from shapes import TRAIN as SHAPE_TRAIN,draw as shape_draw
from objects_v5 import TRAIN,HOLD,draw as object_draw,caption as object_caption
from conditional_v2 import sha_file,diagnostic,summarize
from train import tensor_hash,to_png,PROMPTS
V4_SHA="f103a02b9c38b1b3a1945da89bb2c00df27ec502df0797e902e7780cf0fca491"
SEED=405311
def load(path):
    assert sha_file(path)==V4_SHA
    ck=torch.load(path,map_location="cpu",weights_only=True)
    assert ck["format"]=="uria-pixel-ddpm-x0-v4-native64" and ck["config"]==asdict(CFG) and ck["tokenizer"]==TOKENIZER
    m=Uria(CFG);m.load_state_dict(ck["weights"],strict=True)
    assert tensor_hash(m)=="71bc1dc22f730efedfcb4dd80d1c93298207a91cb87f11edf7178fac5e1851b3"
    assert sum(p.numel() for p in m.parameters())==PARAMS
    return m
def choose(seq,k,offset):
    epoch,slot=divmod(k,len(seq));order=list(seq);random.Random(SEED+offset+epoch).shuffle(order);return order[slot]
def batch(step,b=2):
    xs=[];labels=[];types=[]
    for j in range(b):
        idx=step*b+j;seed=(SEED<<24)+idx+300000000
        # First 600 steps 50% shapes,50% single objects, then 40% shapes,50% objects,10% old scenes.
        if idx<1200:
            kind="shape" if idx%2==0 else "object";k=idx//2
        else:
            cycle,slot=divmod(idx-1200,10)
            kind="shape" if slot in (0,2,5,7) else "scene" if slot==9 else "object"
            k=600+cycle*(4 if kind=="shape" else 1 if kind=="scene" else 5)+sum(1 for q in range(slot) if ("shape" if q in (0,2,5,7) else "scene" if q==9 else "object")==kind)
        if kind=="shape":
            combo=choose(SHAPE_TRAIN,k,100);x=shape_draw(combo,seed,64);text=shape_caption(combo,seed)
        elif kind=="object":
            combo=choose(TRAIN,k,200);x=object_draw(combo,seed);text=object_caption(combo,seed)
        else:
            combo=choose(SCENE_TRAIN,k,300);x=scene(combo,seed);text=scene_caption(combo,seed)
        xs.append(x);labels.append(tokenize(text));types.append(kind)
    return torch.stack(xs),torch.stack(labels),types
def loss(m,images,labels,types,bar,g):
    b=len(images);r=torch.rand(b,generator=g)
    t=torch.where(r<.2,torch.randint(0,200,(b,),generator=g),torch.where(r<.5,torch.randint(200,650,(b,),generator=g),torch.randint(650,1000,(b,),generator=g)))
    a=bar[t,None,None,None];eps=torch.randn(images.shape,generator=g);x=a.sqrt()*images+(1-a).sqrt()*eps
    labels=labels.clone();labels[torch.rand(b,generator=g)<.10]=0
    pred=m(x,t,labels);obj=torch.tensor([k!="scene" for k in types],dtype=torch.bool)[:,None,None,None]
    mask=(images.max(1,keepdim=True).values>-.25).float();weight=1+3*mask*obj
    pix=((pred-images).square()*weight).mean()
    dx=F.l1_loss(pred[:,:,:,1:]-pred[:,:,:,:-1],images[:,:,:,1:]-images[:,:,:,:-1]);dy=F.l1_loss(pred[:,:,1:,:]-pred[:,:,:-1,:],images[:,:,1:,:]-images[:,:,:-1,:])
    # Emphasize high-contrast foreground in object/shape supervision; scene remains unweighted.
    return pix+.30*(dx+dy)
PROBES=[("дерево справа","Tree right *","object"),("гора слева","Mountain left *","object"),("дом справа","House right *","object"),("сакура по центру","Sakura center *","object"),("солнце по центру","Sun center","object"),("зелёное дерево по центру","Green tree center","object"),("нарисуй маленький домик слева","House left paraphrase","object"),("цветущее дерево сакуры справа","Sakura right paraphrase","object"),("снежные горы днем","Prior mountain scene","scene"),("японский лес с сакурами","Prior Japanese scene","scene"),("красный автомобиль по центру","Unseen car","OOV"),("пандусы на марсианском вокзале","Unseen Mars station","OOV")]
def previews(m,old,out,prior):
    shape_rows=[];objects=[]
    for seed in (701,702):
        for i,(prompt,label) in enumerate(PROMPTS):
            before=to_png(sample(old,tokenize(prompt)[None],seed=seed)[0]);after=to_png(sample(m,tokenize(prompt)[None],seed=seed)[0])
            p1=f"v4-shape-{seed}-{i+1:02d}.png";p2=f"v5-shape-{seed}-{i+1:02d}.png";before.save(out/p1);after.save(out/p2)
            v3file=f"v3-shape-{seed}-{i+1:02d}.png";v3=Image.open(prior/v3file).convert("RGB");assert v3.size==(32,32);v3.save(out/v3file)
            shape_rows.append(dict(prompt=prompt,label=label,heldout=i>=4,seed=seed,v3=v3file,v3_diagnostic=diagnostic(v3,prompt),before=p1,after=p2,before_diagnostic=diagnostic(before.resize((32,32),Image.Resampling.NEAREST),prompt),after_diagnostic=diagnostic(after.resize((32,32),Image.Resampling.NEAREST),prompt)))
        for i,(prompt,label,kind) in enumerate(PROBES):
            before=to_png(sample(old,tokenize(prompt)[None],seed=seed)[0]);after=to_png(sample(m,tokenize(prompt)[None],seed=seed)[0])
            p1=f"v4-object-{seed}-{i+1:02d}.png";p2=f"v5-object-{seed}-{i+1:02d}.png";before.save(out/p1);after.save(out/p2)
            objects.append(dict(prompt=prompt,label=label,kind=kind,heldout="*" in label,seed=seed,before=p1,after=p2))
    def grid(rows,n,name,header,three=False):
        pitch=590 if three else 410
        width=1040;height=((n+3)//4)*pitch+50
        g=Image.new("RGB",(width,height),(20,24,28));d=ImageDraw.Draw(g);font=ImageFont.truetype("DejaVuSans.ttf",14);title=ImageFont.truetype("DejaVuSans-Bold.ttf",20);d.text((12,8),header,font=title,fill=(235,240,240))
        for i,r in enumerate(rows[:n]):
            x=i%4*260;y=i//4*pitch+42;d.text((x+9,y),r["label"],font=font,fill=(151,230,202))
            for j,k in enumerate(("v3","before","after") if three else ("before","after")):d.text((x+5,y+30+j*185),("V3","V4","V5")[j] if three else ("V4","V5")[j],font=font,fill=(220,220,220));g.paste(Image.open(out/r[k]).resize((176,176),Image.Resampling.NEAREST),(x+66,y+23+j*185))
        g.save(out/name)
    grid(shape_rows,8,"uria-v5-shapes.png","URIA V3 32px vs V4/V5 64px / SHAPE RETENTION / SEED701",True)
    grid(objects,len(PROBES),"uria-v5-objects.png","URIA V4 vs V5 / RAW NATIVE 64px OBJECTS / SEED701 / * HELD-OUT")
    return shape_rows,objects
def main():
    p=argparse.ArgumentParser();p.add_argument("--v4",required=True);p.add_argument("--out",required=True);p.add_argument("--prior-images");p.add_argument("--steps",type=int,default=2400);p.add_argument("--threads",type=int,default=2);p.add_argument("--smoke",action="store_true");a=p.parse_args()
    assert 1<=a.steps<=2400 and 1<=a.threads<=4
    torch.set_num_threads(a.threads);torch.manual_seed(SEED);torch.use_deterministic_algorithms(True,warn_only=True)
    m=load(a.v4);start_hash=tensor_hash(m);start=time.monotonic();bar=schedule(CFG);g=torch.Generator().manual_seed(SEED)
    opt=torch.optim.AdamW(m.parameters(),lr=1e-4,foreach=False);logs=[];n=2 if a.smoke else a.steps;counts=dict(shape=0,object=0,scene=0)
    for s in range(n):
        m.train();x,t,kinds=batch(s);opt.zero_grad(set_to_none=True);l=loss(m,x,t,kinds,bar,g);l.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step();logs.append(float(l.detach()))
        for k in kinds:counts[k]+=1
        if (s+1)%100==0 or s+1==n:print("URIA_V5",s+1,n,"loss",sum(logs[-100:])/len(logs[-100:]),"sec",time.monotonic()-start,flush=True)
    train_seconds=time.monotonic()-start;assert tensor_hash(m)!=start_hash
    if a.smoke:
        z=sample(m,tokenize("цветущее дерево сакуры справа")[None],steps=4);assert torch.isfinite(z).all() and z.shape==(1,3,64,64)
        print("V5_SMOKE",PARAMS,"native",list(z.shape),"counts",counts,"late mix",batch(604)[2],flush=True);return
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False);del opt;old=load(a.v4)
    path=out/"uria-20m-v5-objects-fp16.pt";final_hash=tensor_hash(m)
    torch.save(dict(format="uria-pixel-ddpm-x0-v5-native64",model="Synthesis Uria V5 compact native64 objects",origin="continued_verified_own_V4",config=asdict(CFG),weights={k:v.detach().cpu().half() for k,v in m.state_dict().items()},tokenizer=TOKENIZER,training_steps=n,previous_checkpoint_sha256=V4_SHA),path)
    m.load_state_dict(torch.load(path,weights_only=True,map_location="cpu")["weights"])
    shapes,objects=previews(m,old,out,Path(a.prior_images));summary={}
    for k in ("v3","before","after"):summary[k]=summarize([dict(heldout=x["heldout"],diagnostic=x[k+"_diagnostic"]) for x in shapes])
    report=dict(model="Uria V5 native64 objects candidate",parameters=PARAMS,config=asdict(CFG),tokenizer=TOKENIZER,parent_checkpoint_sha256=V4_SHA,start_weights_sha=start_hash,trained_fp32_weights_sha=final_hash,saved_checkpoint_sha256=sha_file(path),reloaded_fp16_as_fp32_weights_sha=tensor_hash(m),checkpoint_bytes=path.stat().st_size,training_steps=n,batch=2,training_images_seen=n*2,counts=counts,training_seed=SEED,training_object_combos=len(TRAIN),heldout_object_combinations=sorted(HOLD),optimizer_state_saved=False,train_seconds=train_seconds,total_seconds=time.monotonic()-start,loss_first=logs[0],loss_last=logs[-1],shape_diagnostics=summary,shape_samples=shapes,object_samples=objects,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,limitations="Original illustrated single objects. Object semantics visually inspect same-seed raw PNGs. Arbitrary tokenizer does not guarantee novel concepts. No inference renderer, no deployment.")
    (out/"report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print("URIA_V5_FINAL",json.dumps({k:v for k,v in report.items() if k not in ("shape_samples","object_samples")},ensure_ascii=False),flush=True)
if __name__=="__main__":main()
