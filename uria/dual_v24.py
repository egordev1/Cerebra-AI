"""Native128 longer structural refinement, one short run, no production promotion."""
import argparse,json,time,random,resource
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from dataclasses import asdict
import torch
from torch.nn import functional as F
from native128_v20 import CFG,diagnostic,diagnostic_object,summarize,PROMPTS,KINDS,POS,PARAMS,TOKENIZER,V8_SHA,V12_SHA,SEED,relative_loss,object_native128,icon_native128,load_v8,geometry_teacher,transfer,preview,sample
from shift_v22 import evaluate
from semantic_critic import train_critic,class_objective,NAMES
from objects_v6 import KINDS
from scene_v4 import tokenize
from shapes import TRAIN as SHAPE_TRAIN,draw as shape_draw
from objects_v6 import TRAIN,HOLD,caption as object_caption
from icon_data import CLASSES,load_groups,caption as icon_caption,POS as IPOS,HOLD as IHOLD
from attention_v19 import native_shape_caption
from uria import schedule,Uria
from train import tensor_hash,to_png
from conditional_v2 import sha_file
SEED=243433
V21_SHA="0c3bc24e3ee48838c4fc215e581b238742f1c1b358d9c29bb416cb56de708f9c"
V22_SHA="56040a3afe464a3bdc7df088a5abfedb459d1ee5efb16bf034a6d4d87b31b60e"
def load_parent(path,version):
    sha=V21_SHA if version=="v21" else V22_SHA
    assert sha_file(path)==sha
    ck=torch.load(path,weights_only=True,map_location="cpu");assert ck["format"]==f"uria-pixel-ddpm-x0-{version}-native128" and ck["config"]==asdict(CFG) and ck["tokenizer"]==TOKENIZER
    m=Uria(CFG);m.load_state_dict(ck["weights"],strict=True);assert sum(p.numel() for p in m.parameters())==PARAMS
    return m,sha
def batch(step,data,seen):
    cycle,slot=divmod(step,20);seed=(SEED<<32)+step+31901;r=random.Random(seed)
    if slot in (0,3,5,8,10,13,15,18): # 40% shape structure
        offsets=(0,3,5,8,10,13,15,18);i=cycle*len(offsets)+offsets.index(slot)
        c=SHAPE_TRAIN[i%len(SHAPE_TRAIN)]
        return shape_draw(c,seed,128)[None],tokenize(native_shape_caption(c,seed,canonical=step%2==0))[None],"shape",NAMES.index(c[1])
    if slot in (1,2,4,6,9,11,12,16,19): # 45% retain established objects
        offsets=(1,2,4,6,9,11,12,16,19);i=cycle*len(offsets)+offsets.index(slot)
        c=TRAIN[i%len(TRAIN)];assert c not in HOLD
        return object_native128(c,seed)[None],tokenize(object_caption(c,seed))[None],"object",NAMES.index(c[0])
    keys=list(CLASSES);k=keys[(cycle*3+(7,14,17).index(slot))%len(keys)]
    positions=[p for p in IPOS if p!=IHOLD[k] and (k,p) not in HOLD]
    pos=positions[r.randrange(len(positions))]
    row,art=data[k]["train"][r.randrange(len(data[k]["train"]))];seen.add(row["source"]+":"+row["asset"])
    return icon_native128(art,pos,seed)[None],tokenize(icon_caption(k,pos,seed,canonical=step%2==0))[None],"icon",-1

def structural_loss(pred,target):
    mask=(target.max(1,keepdim=True).values>-.40).float()
    # Exact training target topology, not generated at inference.
    occ=torch.sigmoid((pred.max(1,keepdim=True).values+.40)*9)
    dil=F.max_pool2d(mask,5,1,2);ero=-F.max_pool2d(-mask,5,1,2);ring=(dil-ero).clamp(0,1)
    boundary=((occ-mask).abs()*ring).sum()/ring.sum().clamp_min(1)
    dice=1-(2*(occ*mask).sum()+1)/(occ.sum()+mask.sum()+1)
    # Horizontal/vertical occupancy projections penalize losing rays, trunks, taper and corners.
    projection=F.l1_loss(occ.mean(2),mask.mean(2))+F.l1_loss(occ.mean(3),mask.mean(3))
    # Normalize narrow boundary pixel/color reconstruction independently of full image size.
    edge_color=((pred-target).abs()*ring).sum()/(3*ring.sum()).clamp_min(1)
    # Correct area under foreground rather than shrinking to oversized round blobs.
    area=(occ.mean()-mask.mean()).abs()
    return .8*dice+.6*boundary+1.4*projection+.5*edge_color+2*area
def noise_matched_teacher(anchor,geom,images,eps,labels,t,a,kind):
    y=F.avg_pool2d(images,2);e=2*F.avg_pool2d(eps,2);z64=a.sqrt()*y+(1-a).sqrt()*e
    with torch.no_grad():return (geom if kind=="shape" else anchor)(z64,t,labels)
def loss(m,anchor,geom,critic,images,labels,kind,class_id,bar,g,step):
    t=torch.randint(600,1000,(1,),generator=g) if step%3 else torch.randint(0,600,(1,),generator=g)
    eps=torch.randn(images.shape,generator=g);a=bar[t,None,None,None];z=a.sqrt()*images+(1-a).sqrt()*eps
    dropped=bool(torch.rand((),generator=g)<.08)
    if dropped:labels=torch.zeros_like(labels)
    pred=m(z,t,labels);pix=relative_loss(pred,images);structure=structural_loss(pred,images)
    teacher_loss=pix.new_zeros(())
    if kind!="icon":
        teacher=noise_matched_teacher(anchor,geom,images,eps,labels,t,a,kind)
        teacher_loss=F.l1_loss(F.avg_pool2d(pred,2),teacher)+.35*structural_loss(F.avg_pool2d(pred,2),teacher.clamp(-1,1))
    # Native-resolution two-teacher distillation. V23 is shape specialist; exact V22 is object parent.
    # Teacher guidance only where it is closer to real training target than current student.
    if kind!="icon":
        with torch.no_grad():
            reference=(NATIVE_SHAPE_TEACHER if kind=="shape" else NATIVE_OBJECT_TEACHER)(z,t,labels).clamp(-1,1)
            gate=((reference-images).abs().mean(1,keepdim=True)<(pred.detach()-images).abs().mean(1,keepdim=True)).float()
        gated=((pred-reference).abs()*gate).sum()/(3*gate.sum()).clamp_min(1)
        teacher_loss=.45*teacher_loss+1.4*gated
    # Direct foreground color and edge supervision fights incorrect species and lost stems/rays.
    fg=(images.max(1,keepdim=True).values>-.40).float()
    foreground=((pred-images).abs()*fg).sum()/(3*fg.sum()).clamp_min(1)
    dx=F.l1_loss(pred[:,:,:,1:]-pred[:,:,:,:-1],images[:,:,:,1:]-images[:,:,:,:-1])
    dy=F.l1_loss(pred[:,:,1:,:]-pred[:,:,:-1,:],images[:,:,1:,:]-images[:,:,:-1,:])
    # No single-source classifier objective here; previous V23 object regression motivated this change.
    semantic=foreground+.25*(dx+dy)
    return pix+(.7 if kind=="shape" else .8)*structure+(.9 if kind=="shape" else .7)*teacher_loss+(.35 if kind=="shape" else .8)*semantic,teacher_loss,structure,semantic

def save(m,path,step,parent_kind,parent_sha):
    torch.save(dict(format="uria-pixel-ddpm-x0-v24-native128",model="Synthesis Uria V24 native128 dual teacher",origin="continued_verified_own_"+parent_kind,config=asdict(CFG),weights={k:v.detach().cpu().half() for k,v in m.state_dict().items()},text_pooling="mean",tokenizer=TOKENIZER,training_steps=step,previous_checkpoint_sha256=parent_sha),path)
def read_candidate(path):
    ck=torch.load(path,weights_only=True,map_location="cpu");m=Uria(CFG);m.load_state_dict(ck["weights"],strict=True);return m
def preview24(m,p,out):
    rows=[];groups=[]
    probes=[]
    for seed in (701,702):
        for i,(prompt,label) in enumerate(PROMPTS):
            probes.append((prompt,label,"shape",seed,i>=4))
    for kind in KINDS:
        for pos in POS:
            probes.append((kind+" "+pos,kind+" "+pos,"object",701,(kind,pos) in HOLD))
    for prompt in ("цветная иконка зонта слева","цветная иконка книги справа","цветная иконка машины слева","цветная иконка цветка по центру","лес в Японии","неизвестный космический вокзал"):
        probes.append((prompt,prompt,"stress",704,True))
    for i,(prompt,label,kind,seed,heldout) in enumerate(probes):
        tokens=tokenize(prompt)[None];old=to_png(sample(p,tokens,seed=seed)[0]);new=to_png(sample(m,tokens,seed=seed)[0])
        assert old.size==(64,64) and new.size==(128,128)
        a=f"parent64-{i:02}.png";b=f"v24native128-{i:02}.png";old.save(out/a);new.save(out/b)
        r=dict(prompt=prompt,label=label,kind=kind,seed=seed,heldout=heldout,before=a,after=b)
        if kind=="shape":
            r["before_diagnostic"]=diagnostic(old.resize((32,32),Image.Resampling.NEAREST),prompt);r["after_diagnostic"]=diagnostic(new.resize((32,32),Image.Resampling.NEAREST),prompt)
        elif kind=="object":
            k,pos=prompt.split(" ",1);r["before_diagnostic"]=diagnostic_object(old,(k,pos));r["after_diagnostic"]=diagnostic_object(new.resize((64,64),Image.Resampling.BOX),(k,pos))
        rows.append(r)
    for kind in ("shape","object","stress"):
        arr=[r for r in rows if r["kind"]==kind];w=260*3;h=400*((len(arr)+2)//3)+65
        grid=Image.new("RGB",(w,h),(20,24,28));d=ImageDraw.Draw(grid);font=ImageFont.truetype("DejaVuSans.ttf",13);title=ImageFont.truetype("DejaVuSans-Bold.ttf",18)
        d.text((12,8),"URIA V24 | 64px parent vs NATIVE 128px | same prompt/seed",font=title,fill="white")
        for i,r in enumerate(arr):
            x=i%3*260;y=i//3*400+45
            words=r["label"].split();line="";lines=[]
            for word in words:
                t=(line+" "+word).strip()
                if d.textlength(t,font=font)>248 and line:lines.append(line);line=word
                else:line=t
            lines.append(line)
            for j,l in enumerate(lines[:2]):d.text((x+4,y+j*15),l,font=font,fill=(150,230,200))
            for j,key in enumerate(("before","after")):
                size=(160,160) if key=="before" else (160,160)
                d.text((x+4,y+36+j*174),("64 parent","128 V24")[j],font=font,fill="white");grid.paste(Image.open(out/r[key]).resize(size,Image.Resampling.NEAREST),(x+92,y+32+j*174))
        grid.save(out/f"uria-v24-{kind}.png")
    shape={k:summarize([dict(heldout=r["heldout"],diagnostic=r[k+"_diagnostic"]) for r in rows if r["kind"]=="shape"]) for k in ("before","after")}
    obj={}
    for k in ("before","after"):
        obj[k]={}
        for lbl,rs in (("all",[r for r in rows if r["kind"]=="object"]),("heldout",[r for r in rows if r["kind"]=="object" and r["heldout"]])):
            q=[r[k+"_diagnostic"] for r in rs];obj[k][lbl]=dict(n=len(q),both=sum(r["kind_ok"] and r["position_ok"] for r in q),kind_ok=sum(r["kind_ok"] for r in q),position_ok=sum(r["position_ok"] for r in q))
    return rows,shape,obj

def quantized_eval(m,out,prefix):
    q=Uria(CFG);q.load_state_dict({k:v.detach().cpu().half() for k,v in m.state_dict().items()},strict=True)
    result=evaluate(q,out,prefix);del q;return result

def main():
    p=argparse.ArgumentParser();p.add_argument("--parent-kind",choices=["v21","v22"],required=True);p.add_argument("--parent",required=True);p.add_argument("--v8",required=True);p.add_argument("--v23",required=True);p.add_argument("--v12",required=True);p.add_argument("--icons",required=True);p.add_argument("--out",required=True);p.add_argument("--steps",type=int,default=3000);p.add_argument("--train-seconds",type=int,default=2100);p.add_argument("--threads",type=int,default=2);p.add_argument("--smoke",action="store_true");p.add_argument("--train-only",action="store_true");a=p.parse_args()
    assert 1<=a.steps<=3000 and 1<=a.threads<=4 and 1<=a.train_seconds<=2100
    torch.set_num_threads(a.threads);torch.manual_seed(SEED);torch.use_deterministic_algorithms(True,warn_only=True)
    anchor=load_v8(a.v8);anchor.eval();anchor.requires_grad_(False);geom=geometry_teacher(a.v12)
    m,parent_sha=load_parent(a.parent,a.parent_kind);start_hash=tensor_hash(m)
    global NATIVE_SHAPE_TEACHER,NATIVE_OBJECT_TEACHER
    assert sha_file(a.v23)=="f642a0f91322a2438a6c917868afa39c02a6301ab01bfd46b59528b0d9c57fe5"
    NATIVE_SHAPE_TEACHER=read_candidate(a.v23).eval().requires_grad_(False)
    NATIVE_OBJECT_TEACHER=read_candidate(a.parent).eval().requires_grad_(False)
    critic=None;critic_report={"method":"No learned critic objective; frozen native V23 shape and V22 object teacher, target-error gate + foreground edge/color loss","shape_teacher_sha256":sha_file(a.v23),"object_teacher_sha256":sha_file(a.parent)}
    data=load_groups(a.icons);seen=set();bar=schedule(CFG);g=torch.Generator().manual_seed(SEED);opt=torch.optim.AdamW(m.parameters(),lr=3e-5,foreach=False)
    n=3 if a.smoke else a.steps;wall=time.monotonic();train_sec=0.;logs=[];kd=[];structures=[];semantics=[];counts={"shape":0,"object":0,"icon":0};dev=[]
    if not a.smoke:
        out=Path(a.out);out.mkdir(parents=True,exist_ok=False);best=None;best_score=-1;initial=evaluate(m,out,"initial-dev");dev.append(dict(step=0,**initial))
        # Selection only among genuinely updated candidates; never count initial as trained.
    for i in range(n):
        # 65min optimizer plus 80min pre-eval wall cap, then ~10min fixed final evaluation.
        if not a.smoke and i>0 and (train_sec>=a.train_seconds or time.monotonic()-wall>=2850):break
        step=(0,1,7)[i] if a.smoke else i
        before=time.monotonic()
        x,t,k,class_id=batch(step,data,seen);assert x.shape==(1,3,128,128);counts[k]+=1
        m.train();opt.zero_grad(set_to_none=True);l,d,s,c=loss(m,anchor,geom,critic,x,t,k,class_id,bar,g,step);l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
        logs.append(float(l.detach()));kd.append(float(d.detach()));structures.append(float(s.detach()));semantics.append(float(c.detach()));train_sec+=time.monotonic()-before
        if (i+1)%100==0 or i+1==n:print("URIA_V24",i+1,n,"loss",sum(logs[-100:])/len(logs[-100:]),"optimizer_loop_sec",train_sec,flush=True)
        if not a.smoke and (i+1)%1000==0:
            d=quantized_eval(m,out,f"dev-{i+1}");dev.append(dict(step=i+1,**d))
            print("URIA_V24_DEV",json.dumps({k:v for k,v in dev[-1].items() if k!="rows"},ensure_ascii=False),flush=True)
            if (d["shape"]>=initial["shape"] and d["object_proxy"]>=initial["object_proxy"] and d["score"]>best_score) or best is None:
                best_score=d["score"] if d["shape"]>=initial["shape"] and d["object_proxy"]>=initial["object_proxy"] else -1;best=i+1;save(m,out/"uria-21m-v24-best-dev-fp16.pt",best,a.parent_kind,parent_sha)
    steps=len(logs);assert steps>0 and start_hash!=tensor_hash(m)
    if a.smoke:
        z=sample(m,tokenize("зелёное дерево слева")[None],steps=4);assert z.shape==(1,3,128,128) and torch.isfinite(z).all()
        assert min(structures)>0 and sum(kd)>0 and sum(semantics)>0
        print("V24_SMOKE",PARAMS,"native",list(z.shape),"counts",counts,"train_sec",train_sec,"structure",sum(structures),"mentor",sum(kd),"semantic",sum(semantics),"peak_rss_kib",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True);return
    final=out/"uria-21m-v24-final-fp16.pt";save(m,final,steps,a.parent_kind,parent_sha)
    if not dev or dev[-1]["step"]!=steps:
        d=quantized_eval(m,out,f"dev-{steps}");dev.append(dict(step=steps,**d))
        if (d["shape"]>=initial["shape"] and d["object_proxy"]>=initial["object_proxy"] and d["score"]>best_score) or best is None:best_score=d["score"] if d["shape"]>=initial["shape"] and d["object_proxy"]>=initial["object_proxy"] else -1;best=steps;save(m,out/"uria-21m-v24-best-dev-fp16.pt",steps,a.parent_kind,parent_sha)
    best_path=out/"uria-21m-v24-best-dev-fp16.pt";assert best is not None and best_path.exists()
    # Fresh fixed test accessed only after development selection; no test-driven revision.
    checkpoint_report=dict(model="Uria V24 native128 dual native teacher candidate",parameters=PARAMS,config=asdict(CFG),tokenizer=TOKENIZER,parent_kind=a.parent_kind,parent_checkpoint_sha256=parent_sha,old_object_anchor_sha256=V8_SHA,geometry_teacher_sha256=V12_SHA,start_weights_sha=start_hash,training_steps=steps,batch=1,training_images_seen=steps,counts=counts,icon_unique_source_assets_seen=len(seen),train_seconds=train_sec,train_and_dev_wall_seconds=time.monotonic()-wall,loss_first=logs[0],loss_last=logs[-1],teacher_loss_mean=sum(kd)/steps,structural_loss_mean=sum(structures)/steps,semantic_loss_mean=sum(semantics)/steps,development=dev,selected_dev_step=best,initial_dev_score=initial["score"],selected_dev_score=next(v["score"] for v in dev if v["step"]==best),selected_eligible=best_score>initial["score"],saved_checkpoint_sha256=sha_file(best_path),checkpoint_bytes=best_path.stat().st_size,final_checkpoint_sha256=sha_file(final),final_checkpoint_bytes=final.stat().st_size,critic=critic_report,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (out/"training-complete.json").write_text(json.dumps(checkpoint_report,ensure_ascii=False,indent=2)+"\n")
    print("URIA_V24_TRAIN_COMPLETE",json.dumps({k:v for k,v in checkpoint_report.items() if k!="development"},ensure_ascii=False),flush=True)
    if a.train_only:return
    chosen=read_candidate(best_path);rows,shape,obj=preview24(chosen,anchor,out)
    report=dict(model="Uria V24 native128 dual native teacher candidate",parameters=PARAMS,config=asdict(CFG),tokenizer=TOKENIZER,parent_kind=a.parent_kind,parent_checkpoint_sha256=parent_sha,old_object_anchor_sha256=V8_SHA,geometry_teacher_sha256=V12_SHA,start_weights_sha=start_hash,training_steps=steps,batch=1,training_images_seen=steps,counts=counts,icon_unique_source_assets_seen=len(seen),train_seconds=train_sec,total_seconds=time.monotonic()-wall,loss_first=logs[0],loss_last=logs[-1],teacher_loss_mean=sum(kd)/steps,structural_loss_mean=sum(structures)/steps,semantic_loss_mean=sum(semantics)/steps,critic=critic_report,development=dev,selected_dev_step=best,initial_dev_score=initial["score"],selected_dev_score=next(v["score"] for v in dev if v["step"]==best),selected_eligible=best_score>initial["score"],saved_checkpoint_sha256=sha_file(best_path),checkpoint_bytes=best_path.stat().st_size,final_checkpoint_sha256=sha_file(final),final_checkpoint_bytes=final.stat().st_size,reloaded_fp16_as_fp32_weights_sha=tensor_hash(chosen),shape_diagnostics=shape,object_template_diagnostics=obj,generation_samples=rows,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,limitations="Best updated checkpoint selected only on dedicated development seeds; fixed final test not used for selection. Eligibility requires improvement over initial dev; no automatic promotion. Native128 outputs, heuristic geometry and RGB-template proxy only.")
    (out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n");print("URIA_V24_FINAL",json.dumps({k:v for k,v in report.items() if k not in ("generation_samples","development")},ensure_ascii=False),flush=True)
if __name__=="__main__":main()
