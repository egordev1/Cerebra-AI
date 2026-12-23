"""Native128 longer structural refinement, one short run, no production promotion."""
import argparse,json,time,random,resource
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from dataclasses import asdict
import torch
from torch.nn import functional as F
from native128_v20 import CFG,diagnostic,diagnostic_object,summarize,PROMPTS,KINDS,POS,PARAMS,TOKENIZER,V8_SHA,V12_SHA,SEED,relative_loss,object_native128,icon_native128,load_v8,geometry_teacher,transfer,preview,sample
from dev_select import V20_SHA,load_v20
from structure_v21 import read_candidate as read_v21
from objects_v6 import KINDS,POS
from scene_v4 import tokenize
from shapes import TRAIN as SHAPE_TRAIN,draw as shape_draw
from objects_v6 import TRAIN,HOLD,caption as object_caption
from icon_data import CLASSES,load_groups,caption as icon_caption,POS as IPOS,HOLD as IHOLD
from attention_v19 import native_shape_caption
from uria import schedule,Uria
from train import tensor_hash,to_png
from conditional_v2 import sha_file
SEED=223433
V21_SHA="0c3bc24e3ee48838c4fc215e581b238742f1c1b358d9c29bb416cb56de708f9c"
def load_v21(path):
    assert sha_file(path)==V21_SHA
    ck=torch.load(path,weights_only=True,map_location="cpu")
    assert ck["format"]=="uria-pixel-ddpm-x0-v21-native128" and ck["config"]==asdict(CFG) and ck["tokenizer"]==TOKENIZER
    m=Uria(CFG);m.load_state_dict(ck["weights"],strict=True);assert sum(p.numel() for p in m.parameters())==PARAMS
    return m
def evaluate(m,folder=None,prefix="dev"):
    # Separate development seeds and paraphrased known combos, never final heldout test.
    rng=random.Random(22000031);sh=[c for c in sorted(SHAPE_TRAIN) if " ".join(c) not in {p for p,_ in PROMPTS}];rng.shuffle(sh)
    probes=[(" ".join(c),"shape",None,220701+i) for i,c in enumerate(sh[:8])]
    paraphrase={"слева":"в левой половине","по центру":"в середине картинки","справа":"в правой половине"}
    for i,(k,p) in enumerate(sorted(TRAIN)):
        assert (k,p) not in HOLD
        probes.append((f"изобрази {k} {paraphrase[p]}","object",(k,p),220901+i))
    rows=[];start=time.monotonic()
    for i,(prompt,kind,combo,seed) in enumerate(probes):
        im=to_png(sample(m,tokenize(prompt)[None],seed=seed,steps=16)[0])
        if kind=="shape":
            d=diagnostic(im.resize((32,32),Image.Resampling.NEAREST),prompt);ok=bool(d["color_ok"] and d["position_ok"] and d["shape_ok"])
        else:
            d=diagnostic_object(im.resize((64,64),Image.Resampling.BOX),combo);ok=bool(d["kind_ok"] and d["position_ok"])
        fn=f"{prefix}-{i:02}.png"
        if folder is not None:im.save(Path(folder)/fn)
        rows.append(dict(prompt=prompt,kind=kind,seed=seed,passed=ok,diagnostic=d,file=fn))
    shape=sum(x["passed"] for x in rows if x["kind"]=="shape");obj=sum(x["passed"] for x in rows if x["kind"]=="object")
    return dict(shape=shape,shape_count=8,object_proxy=obj,object_count=len(TRAIN),score=shape+2*obj,seconds=time.monotonic()-start,rows=rows)
def batch(step,data,seen):
    cycle,slot=divmod(step,20);seed=(SEED<<32)+step+31901;r=random.Random(seed)
    if slot in (0,3,5,8,10,13,15,18): # 40% shape structure
        offsets=(0,3,5,8,10,13,15,18);i=cycle*len(offsets)+offsets.index(slot)
        c=SHAPE_TRAIN[i%len(SHAPE_TRAIN)]
        return shape_draw(c,seed,128)[None],tokenize(native_shape_caption(c,seed,canonical=step%2==0))[None],"shape",0
    if slot in (1,2,4,6,9,11,12,16,19): # 45% retain established objects
        offsets=(1,2,4,6,9,11,12,16,19);i=cycle*len(offsets)+offsets.index(slot)
        k=KINDS[i%len(KINDS)];opts=sorted([c for c in TRAIN if c[0]==k],key=lambda c:POS.index(c[1]))
        pairs=[(a,b) for a in opts for b in opts if a!=b];a,b=pairs[(i//len(KINDS))%len(pairs)]
        assert a in TRAIN and b in TRAIN and a not in HOLD and b not in HOLD
        shift=(POS.index(b[1])-POS.index(a[1]))*30
        x=torch.stack([object_native128(a,seed),object_native128(b,seed)])
        # Explicit paired position captions. No inference rules and no heldout position exposure.
        if i%3==0:prompts=[" ".join(a)," ".join(b)]
        else:prompts=["нарисуй "+a[0]+" "+a[1],"нарисуй "+b[0]+" "+b[1]]
        return x,torch.stack([tokenize(v) for v in prompts]),"object",shift
    keys=list(CLASSES);k=keys[(cycle*3+(7,14,17).index(slot))%len(keys)]
    positions=[p for p in IPOS if p!=IHOLD[k] and (k,p) not in HOLD]
    pos=positions[r.randrange(len(positions))]
    row,art=data[k]["train"][r.randrange(len(data[k]["train"]))];seen.add(row["source"]+":"+row["asset"])
    return icon_native128(art,pos,seed)[None],tokenize(icon_caption(k,pos,seed,canonical=step%2==0))[None],"icon",0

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
def loss(m,anchor,geom,images,labels,kind,shift,bar,g,step):
    n=len(images);t0=torch.randint(600,1000,(1,),generator=g) if step%3 else torch.randint(0,600,(1,),generator=g);t=t0.expand(n)
    eps=torch.randn(images.shape,generator=g)
    if kind=="object":
        eps[1]=torch.roll(eps[0],shift,dims=-1)
    a=bar[t,None,None,None];z=a.sqrt()*images+(1-a).sqrt()*eps
    dropped=bool(torch.rand((),generator=g)<.07)
    if dropped:labels=torch.zeros_like(labels)
    pred=m(z,t,labels);pix=relative_loss(pred,images);structure=structural_loss(pred,images)
    teacher_loss=pix.new_zeros(());equiv=pix.new_zeros(())
    if kind!="icon":
        teacher=noise_matched_teacher(anchor,geom,images,eps,labels,t,a,kind)
        teacher_loss=F.l1_loss(F.avg_pool2d(pred,2),teacher)+.35*structural_loss(F.avg_pool2d(pred,2),teacher.clamp(-1,1))
    if kind=="object" and not dropped:
        p0=torch.roll(pred[0],shift,dims=-1);x0=torch.roll(images[0],shift,dims=-1)
        valid=torch.ones((1,128,128),dtype=pred.dtype)
        if shift>0:valid[:,:,:shift]=0
        elif shift<0:valid[:,:,shift:]=0
        same=(x0-images[1]).abs().max(0,keepdim=True).values<.02
        fg=(images[1].max(0,keepdim=True).values>-.4).float()
        w=valid*same*(1+4*fg)
        equiv=((p0-pred[1]).abs().mean(0,keepdim=True)*w).sum()/w.sum().clamp_min(1)
    return pix+.55*structure+(.8 if kind=="object" else .6)*teacher_loss+1.1*equiv,teacher_loss,structure,equiv
def save(m,path,step,parent_kind,parent_sha):
    torch.save(dict(format="uria-pixel-ddpm-x0-v22-native128",model="Synthesis Uria V22 native128 shift equivariance",origin="continued_verified_own_"+parent_kind,config=asdict(CFG),weights={k:v.detach().cpu().half() for k,v in m.state_dict().items()},text_pooling="mean",tokenizer=TOKENIZER,training_steps=step,previous_checkpoint_sha256=parent_sha),path)
def read_candidate(path):
    ck=torch.load(path,weights_only=True,map_location="cpu");m=Uria(CFG);m.load_state_dict(ck["weights"],strict=True);return m
def preview21(m,p,out):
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
        a=f"parent64-{i:02}.png";b=f"v22native128-{i:02}.png";old.save(out/a);new.save(out/b)
        r=dict(prompt=prompt,label=label,kind=kind,seed=seed,heldout=heldout,before=a,after=b)
        if kind=="shape":
            r["before_diagnostic"]=diagnostic(old.resize((32,32),Image.Resampling.NEAREST),prompt);r["after_diagnostic"]=diagnostic(new.resize((32,32),Image.Resampling.NEAREST),prompt)
        elif kind=="object":
            k,pos=prompt.split(" ",1);r["before_diagnostic"]=diagnostic_object(old,(k,pos));r["after_diagnostic"]=diagnostic_object(new.resize((64,64),Image.Resampling.BOX),(k,pos))
        rows.append(r)
    for kind in ("shape","object","stress"):
        arr=[r for r in rows if r["kind"]==kind];w=260*3;h=400*((len(arr)+2)//3)+65
        grid=Image.new("RGB",(w,h),(20,24,28));d=ImageDraw.Draw(grid);font=ImageFont.truetype("DejaVuSans.ttf",13);title=ImageFont.truetype("DejaVuSans-Bold.ttf",18)
        d.text((12,8),"URIA V22 | 64px parent vs NATIVE 128px | same prompt/seed",font=title,fill="white")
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
                d.text((x+4,y+36+j*174),("64 parent","128 V22")[j],font=font,fill="white");grid.paste(Image.open(out/r[key]).resize(size,Image.Resampling.NEAREST),(x+92,y+32+j*174))
        grid.save(out/f"uria-v22-{kind}.png")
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
    p=argparse.ArgumentParser();p.add_argument("--v21",required=True);p.add_argument("--v8",required=True);p.add_argument("--v12",required=True);p.add_argument("--icons",required=True);p.add_argument("--out",required=True);p.add_argument("--steps",type=int,default=3000);p.add_argument("--train-seconds",type=int,default=3600);p.add_argument("--threads",type=int,default=2);p.add_argument("--smoke",action="store_true");a=p.parse_args()
    assert 1<=a.steps<=3000 and 1<=a.threads<=4 and 1<=a.train_seconds<=3600
    torch.set_num_threads(a.threads);torch.manual_seed(SEED);torch.use_deterministic_algorithms(True,warn_only=True)
    anchor=load_v8(a.v8);anchor.eval();anchor.requires_grad_(False);geom=geometry_teacher(a.v12)
    m=load_v21(a.v21);a.parent_kind="v21";parent_sha=V21_SHA;start_hash=tensor_hash(m)
    data=load_groups(a.icons);seen=set();bar=schedule(CFG);g=torch.Generator().manual_seed(SEED);opt=torch.optim.AdamW(m.parameters(),lr=4e-5,foreach=False)
    n=3 if a.smoke else a.steps;wall=time.monotonic();train_sec=0.;logs=[];kd=[];structures=[];equivs=[];counts={"shape":0,"object":0,"icon":0};dev=[]
    if not a.smoke:
        out=Path(a.out);out.mkdir(parents=True,exist_ok=False);best=None;best_score=-1;initial=evaluate(m,out,"initial-dev");dev.append(dict(step=0,**initial))
        # Selection only among genuinely updated candidates; never count initial as trained.
    for i in range(n):
        # 65min optimizer plus 80min pre-eval wall cap, then ~10min fixed final evaluation.
        if not a.smoke and i>0 and (train_sec>=a.train_seconds or time.monotonic()-wall>=4500):break
        step=(0,1,7)[i] if a.smoke else i
        before=time.monotonic()
        x,t,k,shift=batch(step,data,seen);assert x.shape==(2 if k=="object" else 1,3,128,128);counts[k]+=len(x)
        m.train();opt.zero_grad(set_to_none=True);l,d,s,e=loss(m,anchor,geom,x,t,k,shift,bar,g,step);l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
        logs.append(float(l.detach()));kd.append(float(d.detach()));structures.append(float(s.detach()));equivs.append(float(e.detach()));train_sec+=time.monotonic()-before
        if (i+1)%100==0 or i+1==n:print("URIA_V22",i+1,n,"loss",sum(logs[-100:])/len(logs[-100:]),"optimizer_loop_sec",train_sec,flush=True)
        if not a.smoke and (i+1)%750==0:
            d=quantized_eval(m,out,f"dev-{i+1}");dev.append(dict(step=i+1,**d))
            print("URIA_V22_DEV",json.dumps({k:v for k,v in dev[-1].items() if k!="rows"},ensure_ascii=False),flush=True)
            if d["score"]>best_score:
                best_score=d["score"];best=i+1;save(m,out/"uria-21m-v22-best-dev-fp16.pt",best,a.parent_kind,parent_sha)
    steps=len(logs);assert steps>0 and start_hash!=tensor_hash(m)
    if a.smoke:
        z=sample(m,tokenize("зелёное дерево слева")[None],steps=4);assert z.shape==(1,3,128,128) and torch.isfinite(z).all()
        assert min(structures)>0 and sum(kd)>0 and sum(equivs)>0
        print("V22_SMOKE",PARAMS,"native",list(z.shape),"counts",counts,"train_sec",train_sec,"structure",sum(structures),"mentor",sum(kd),"shift_alignment",sum(equivs),"peak_rss_kib",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True);return
    final=out/"uria-21m-v22-final-fp16.pt";save(m,final,steps,a.parent_kind,parent_sha)
    if not dev or dev[-1]["step"]!=steps:
        d=quantized_eval(m,out,f"dev-{steps}");dev.append(dict(step=steps,**d))
        if d["score"]>best_score:best_score=d["score"];best=steps;save(m,out/"uria-21m-v22-best-dev-fp16.pt",steps,a.parent_kind,parent_sha)
    best_path=out/"uria-21m-v22-best-dev-fp16.pt";assert best is not None and best_path.exists()
    # Fresh fixed test accessed only after development selection; no test-driven revision.
    chosen=read_candidate(best_path);rows,shape,obj=preview21(chosen,anchor,out)
    report=dict(model="Uria V22 native128 shift-equivariant candidate",parameters=PARAMS,config=asdict(CFG),tokenizer=TOKENIZER,parent_kind=a.parent_kind,parent_checkpoint_sha256=parent_sha,old_object_anchor_sha256=V8_SHA,geometry_teacher_sha256=V12_SHA,start_weights_sha=start_hash,training_steps=steps,batch="1 shapes/icons, 2 old-object pairs",training_images_seen=sum(counts.values()),counts=counts,icon_unique_source_assets_seen=len(seen),train_seconds=train_sec,total_seconds=time.monotonic()-wall,loss_first=logs[0],loss_last=logs[-1],teacher_loss_mean=sum(kd)/steps,structural_loss_mean=sum(structures)/steps,shift_alignment_loss_mean=sum(equivs)/steps,development=dev,selected_dev_step=best,initial_dev_score=initial["score"],selected_dev_score=best_score,selected_eligible=best_score>initial["score"],saved_checkpoint_sha256=sha_file(best_path),checkpoint_bytes=best_path.stat().st_size,final_checkpoint_sha256=sha_file(final),final_checkpoint_bytes=final.stat().st_size,reloaded_fp16_as_fp32_weights_sha=tensor_hash(chosen),shape_diagnostics=shape,object_template_diagnostics=obj,generation_samples=rows,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,limitations="Best updated checkpoint selected only on dedicated development seeds; fixed final test not used for selection. Eligibility requires improvement over initial dev; no automatic promotion. Native128 outputs, heuristic geometry and RGB-template proxy only.")
    (out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n");print("URIA_V22_FINAL",json.dumps({k:v for k,v in report.items() if k not in ("generation_samples","development")},ensure_ascii=False),flush=True)
if __name__=="__main__":main()
