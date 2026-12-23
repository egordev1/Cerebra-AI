"""Native 128x128 pixel diffusion research. No pretrained, no prompt parser, no upscaling at inference."""
import argparse,json,time,random,resource,math
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import torch
from torch.nn import functional as F
from uria import Uria,schedule
from native64 import CFG as CFG64,PARAMS,sample
from attention_v19 import TokenAttentionUria,load as load_v8,geometry_teacher,native_shape_caption,V8_SHA,V12_SHA,diagnostic_object
from scene_v4 import TOKENIZER,tokenize
from shapes import TRAIN as SHAPE_TRAIN,draw as shape_draw
from objects_v6 import TRAIN,HOLD,KINDS,POS,caption as object_caption,tint
from icon_data import CLASSES,load_groups,caption as icon_caption,POS as IPOS,HOLD as IHOLD
from conditional_v2 import sha_file,diagnostic,summarize
from train import tensor_hash,to_png,PROMPTS
CFG=replace(CFG64,resolution=128)
SEED=203188
class Draw128:
    # Draw actual vector geometry on a 128px raster. Scale coordinates, not pixels.
    def __init__(self,im):self.d=ImageDraw.Draw(im)
    def xy(self,x):return tuple(self.xy(v) if isinstance(v,(list,tuple)) else round(v*2) for v in x)
    def ellipse(self,xy,**k):self.d.ellipse(self.xy(xy),**k)
    def rectangle(self,xy,**k):self.d.rectangle(self.xy(xy),**k)
    def polygon(self,xy,**k):self.d.polygon(self.xy(xy),**k)
    def line(self,xy,width=1,**k):self.d.line(self.xy(xy),width=width*2,**k)
    def rounded_rectangle(self,xy,radius=0,**k):self.d.rounded_rectangle(self.xy(xy),radius=radius*2,**k)
def object_native128(combo,seed):
    kind,pos=combo;r=random.Random(seed)
    bg=tint((20,23,26),r,4);im=Image.new("RGB",(128,128),bg);d=Draw128(im)
    cx={"слева":17,"по центру":32,"справа":47}[pos]+r.randint(-1,1)
    cy=33+r.randint(-1,1);s=r.randint(12,13)
    if kind in ("дерево","сакура"):
        trunk=tint((160,89,44),r);d.rounded_rectangle((cx-3,cy-1,cx+3,cy+s+5),radius=1,fill=trunk)
        # Clear trunk plus single crown. Sakura is visibly pink instead of green.
        c=tint((237,119,164) if kind=="сакура" else (51,184,76),r)
        for ox,oy,rs in ((0,-8,8),(-7,-3,7),(7,-3,7),(0,0,8)):
            rr=max(5,rs+r.randint(-1,1));x=cx+ox;y=cy+oy-3
            d.ellipse((x-rr,y-rr,x+rr,y+rr),fill=tint(c,r,10))
        if kind=="сакура":
            for _ in range(7):
                x=cx+r.randint(-8,8);y=cy+r.randint(-10,1)
                d.ellipse((x-1,y-1,x+1,y+1),fill=tint((249,196,215),r,7))
    elif kind=="гора":
        top=cy-s;bottom=cy+s;c=tint((135,149,176),r)
        d.polygon([(cx,top),(cx-s,bottom),(cx+s,bottom)],fill=c)
        d.polygon([(cx,top),(cx-5,top+9),(cx,top+7),(cx+5,top+10)],fill=tint((237,239,244),r,5))
        d.polygon([(cx,top+7),(cx+5,top+10),(cx+s,bottom),(cx+2,bottom)],fill=tint((80,99,130),r))
    elif kind=="дом":
        b=cy+s;roof=cy-s;top=cy-2;w=s-2
        d.rectangle((cx-w,top,cx+w,b),fill=tint((210,159,101),r))
        d.polygon([(cx,roof),(cx-s-1,top),(cx+s+1,top)],fill=tint((183,65,58),r))
        d.rectangle((cx-3,b-9,cx+3,b),fill=tint((91,57,38),r))
        d.rectangle((cx-w+3,top+3,cx-w+7,top+7),fill=(255,235,146))
        d.rectangle((cx+w-7,top+3,cx+w-3,top+7),fill=(255,235,146))
    elif kind=="солнце":
        rad=s-4;c=tint((243,195,52),r)
        d.ellipse((cx-rad,cy-rad,cx+rad,cy+rad),fill=c)
        import math
        for j in range(8):
            a=math.pi*j/4
            d.line((round(cx+(rad+2)*math.cos(a)),round(cy+(rad+2)*math.sin(a)),round(cx+(rad+6)*math.cos(a)),round(cy+(rad+6)*math.sin(a))),fill=c,width=3)
    else:raise ValueError("training object")
    return torch.from_numpy(np.asarray(im,dtype=np.float32).copy()).permute(2,0,1)/127.5-1

def icon_native128(im,pos,seed):
    rng=random.Random(seed);n=rng.randint(54,72);obj=im.copy()
    obj.thumbnail((n,n),Image.Resampling.LANCZOS)
    # Noto SVG rasterized by source acquisition at 128; original Twemoji 72px source limit disclosed.
    if max(obj.size)<n:
        scale=n/max(obj.size);obj=obj.resize((round(obj.width*scale),round(obj.height*scale)),Image.Resampling.LANCZOS)
    x={"слева":34,"по центру":64,"справа":94}[pos]+rng.randint(-2,2);y=64+rng.randint(-4,4)
    out=Image.new("RGBA",(128,128),(18,20,23,255));out.alpha_composite(obj,(x-obj.width//2,y-obj.height//2))
    return torch.from_numpy(np.asarray(out.convert("RGB"),dtype=np.float32).copy()).permute(2,0,1)/127.5-1

def parent(path,kind,sha):
    if kind=="v8":
        assert sha==V8_SHA
        return load_v8(path)
    assert kind=="v19" and sha_file(path)==sha
    ck=torch.load(path,map_location="cpu",weights_only=True);assert ck["format"]=="uria-pixel-ddpm-x0-v19-native64" and ck["config"]==asdict(CFG64) and ck["tokenizer"]==TOKENIZER
    assert ck["text_pooling"]=="mean50_learned_attention50_reuse_padding_row"
    m=TokenAttentionUria(CFG64);m.load_state_dict(ck["weights"],strict=True);assert sum(p.numel() for p in m.parameters())==PARAMS
    return m
def transfer(p):
    typ=TokenAttentionUria if isinstance(p,TokenAttentionUria) else Uria
    m=typ(CFG);m.load_state_dict(p.state_dict(),strict=True)
    assert tensor_hash(m)==tensor_hash(p) and sum(v.numel() for v in m.parameters())==PARAMS
    return m
def batch(step,data,seen):
    rng=random.Random(SEED+step);slot=step%10;seed=(SEED<<32)+step+10101
    if slot in (0,3,6): # 30% shapes, train-only combinations
        combo=SHAPE_TRAIN[(step//3)%len(SHAPE_TRAIN)]
        return shape_draw(combo,seed,128)[None],tokenize(native_shape_caption(combo,seed,canonical=step%2==0))[None],"shape"
    if slot in (1,2,4,7,9): # 50% old object retention
        combo=TRAIN[(step//2)%len(TRAIN)];assert combo not in HOLD
        return object_native128(combo,seed)[None],tokenize(object_caption(combo,seed))[None],"object"
    # 20% actual licensed artist illustrations, disjoint heldout source
    keys=list(CLASSES);k=keys[(step//2)%len(keys)];positions=[p for p in IPOS if p!=IHOLD[k] and (k,p) not in HOLD]
    pos=positions[rng.randrange(len(positions))]
    row,art=data[k]["train"][rng.randrange(len(data[k]["train"]))]
    seen.add(row["source"]+":"+row["asset"])
    return icon_native128(art,pos,seed)[None],tokenize(icon_caption(k,pos,seed,canonical=step%2==0))[None],"icon"
def relative_loss(pred,target):
    mask=(target.max(1,keepdim=True).values>-.4).float()
    e=(pred-target).abs().mean(1,keepdim=True)
    fg=(e*mask).sum()/mask.sum().clamp_min(1)
    bg=(e*(1-mask)).sum()/(1-mask).sum().clamp_min(1)
    dx=F.l1_loss(pred[:,:,:,1:]-pred[:,:,:,:-1],target[:,:,:,1:]-target[:,:,:,:-1])
    dy=F.l1_loss(pred[:,:,1:,:]-pred[:,:,:-1,:],target[:,:,1:,:]-target[:,:,:-1,:])
    return .65*fg+.35*bg+.3*(dx+dy)+.5*F.l1_loss(F.avg_pool2d(pred,4),F.avg_pool2d(target,4))
def loss(m,anchor,geom,images,labels,kind,bar,g,step):
    t=torch.randint(600,1000,(1,),generator=g) if step%3 else torch.randint(0,600,(1,),generator=g)
    eps=torch.randn(images.shape,generator=g);a=bar[t,None,None,None];z=a.sqrt()*images+(1-a).sqrt()*eps
    if torch.rand((),generator=g)<.10:labels=torch.zeros_like(labels)
    pred=m(z,t,labels);pix=relative_loss(pred,images)
    teacher_loss=pix.new_zeros(())
    if kind!="icon":
        # Average of four iid N(0,1) has sd 1/2. Multiply by 2 to retain exact noise variance.
        y=F.avg_pool2d(images,2);e=2*F.avg_pool2d(eps,2)
        z64=a.sqrt()*y+(1-a).sqrt()*e
        with torch.no_grad():teacher=(geom if kind=="shape" else anchor)(z64,t,labels)
        teacher_loss=F.l1_loss(F.avg_pool2d(pred,2),teacher)
    return pix+.45*teacher_loss,teacher_loss
def preview(m,p,out):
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
        a=f"parent64-{i:02}.png";b=f"v20native128-{i:02}.png";old.save(out/a);new.save(out/b)
        r=dict(prompt=prompt,label=label,kind=kind,seed=seed,heldout=heldout,before=a,after=b)
        if kind=="shape":
            r["before_diagnostic"]=diagnostic(old.resize((32,32),Image.Resampling.NEAREST),prompt);r["after_diagnostic"]=diagnostic(new.resize((32,32),Image.Resampling.NEAREST),prompt)
        elif kind=="object":
            k,pos=prompt.split(" ",1);r["before_diagnostic"]=diagnostic_object(old,(k,pos));r["after_diagnostic"]=diagnostic_object(new.resize((64,64),Image.Resampling.BOX),(k,pos))
        rows.append(r)
    for kind in ("shape","object","stress"):
        arr=[r for r in rows if r["kind"]==kind];w=260*3;h=400*((len(arr)+2)//3)+65
        grid=Image.new("RGB",(w,h),(20,24,28));d=ImageDraw.Draw(grid);font=ImageFont.truetype("DejaVuSans.ttf",13);title=ImageFont.truetype("DejaVuSans-Bold.ttf",18)
        d.text((12,8),"URIA V20 | 64px parent vs NATIVE 128px | same prompt/seed",font=title,fill="white")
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
                d.text((x+4,y+36+j*174),("64 parent","128 V20")[j],font=font,fill="white");grid.paste(Image.open(out/r[key]).resize(size,Image.Resampling.NEAREST),(x+92,y+32+j*174))
        grid.save(out/f"uria-v20-{kind}.png")
    shape={k:summarize([dict(heldout=r["heldout"],diagnostic=r[k+"_diagnostic"]) for r in rows if r["kind"]=="shape"]) for k in ("before","after")}
    obj={}
    for k in ("before","after"):
        obj[k]={}
        for lbl,rs in (("all",[r for r in rows if r["kind"]=="object"]),("heldout",[r for r in rows if r["kind"]=="object" and r["heldout"]])):
            q=[r[k+"_diagnostic"] for r in rs];obj[k][lbl]=dict(n=len(q),both=sum(r["kind_ok"] and r["position_ok"] for r in q),kind_ok=sum(r["kind_ok"] for r in q),position_ok=sum(r["position_ok"] for r in q))
    return rows,shape,obj
def main():
    p=argparse.ArgumentParser();p.add_argument("--parent",required=True);p.add_argument("--parent-kind",choices=["v8","v19"],required=True);p.add_argument("--parent-sha",required=True);p.add_argument("--v8",required=True);p.add_argument("--v12",required=True);p.add_argument("--icons",required=True);p.add_argument("--out",required=True);p.add_argument("--steps",type=int,default=600);p.add_argument("--threads",type=int,default=2);p.add_argument("--smoke",action="store_true");a=p.parse_args()
    assert 1<=a.steps<=900 and 1<=a.threads<=4
    torch.set_num_threads(a.threads);torch.manual_seed(SEED);torch.use_deterministic_algorithms(True,warn_only=True)
    old=parent(a.parent,a.parent_kind,a.parent_sha);m=transfer(old);start_hash=tensor_hash(m);old.eval();old.requires_grad_(False)
    anchor=load_v8(a.v8);anchor.eval();anchor.requires_grad_(False);geom=geometry_teacher(a.v12)
    data=load_groups(a.icons);seen=set();bar=schedule(CFG);g=torch.Generator().manual_seed(SEED)
    opt=torch.optim.AdamW(m.parameters(),lr=5e-5,foreach=False);n=3 if a.smoke else a.steps;start=time.monotonic();logs=[];kd=[];counts={"shape":0,"object":0,"icon":0}
    for i in range(n):
        # smoke covers actual shape/object/icon branches.
        step=(0,1,5)[i] if a.smoke else i
        x,t,k=batch(step,data,seen);assert x.shape==(1,3,128,128);counts[k]+=1
        m.train();opt.zero_grad(set_to_none=True);l,d=loss(m,anchor,geom,x,t,k,bar,g,step);l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step();logs.append(float(l.detach()));kd.append(float(d.detach()))
        if (i+1)%50==0 or i+1==n:print("URIA_V20",i+1,n,"loss",sum(logs[-50:])/len(logs[-50:]),"train_sec",time.monotonic()-start,flush=True)
    sec=time.monotonic()-start;assert start_hash!=tensor_hash(m)
    if a.smoke:
        begin=time.monotonic();z=sample(m,tokenize("зелёное дерево слева")[None],steps=4);assert z.shape==(1,3,128,128) and torch.isfinite(z).all()
        print("V20_SMOKE",PARAMS,"native",list(z.shape),"counts",counts,"train_sec",sec,"four_step_sample_sec",time.monotonic()-begin,"peak_rss_kib",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True);return
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False);del opt
    path=out/"uria-21m-v20-native128-fp16.pt";rawhash=tensor_hash(m)
    torch.save(dict(format="uria-pixel-ddpm-x0-v20-native128",model="Synthesis Uria V20 native128 experimental",origin="continued_verified_own_"+a.parent_kind,config=asdict(CFG),weights={k:v.detach().cpu().half() for k,v in m.state_dict().items()},text_pooling="mean50_learned_attention50_reuse_padding_row" if a.parent_kind=="v19" else "mean",tokenizer=TOKENIZER,training_steps=n,previous_checkpoint_sha256=a.parent_sha),path)
    m.load_state_dict(torch.load(path,weights_only=True,map_location="cpu")["weights"],strict=True)
    rows,shapes,objects=preview(m,old,out)
    report=dict(model="Uria V20 native128 experimental",parameters=PARAMS,config=asdict(CFG),tokenizer=TOKENIZER,parent_kind=a.parent_kind,parent_checkpoint_sha256=a.parent_sha,old_object_anchor_sha256=V8_SHA,geometry_teacher_sha256=V12_SHA,start_weights_sha=start_hash,trained_fp32_weights_sha=rawhash,saved_checkpoint_sha256=sha_file(path),reloaded_fp16_as_fp32_weights_sha=tensor_hash(m),checkpoint_bytes=path.stat().st_size,training_steps=n,batch=1,training_images_seen=n,counts=counts,icon_unique_source_assets_seen=len(seen),train_seconds=sec,total_seconds=time.monotonic()-start,loss_first=logs[0],loss_last=logs[-1],teacher_loss_mean=sum(kd)/len(kd),shape_diagnostics=shapes,object_template_diagnostics=objects,generation_samples=rows,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,limitations="Native128 actual denoising, no decoded upscaling. Original licensed art source limited to 72 or 128 pixels and procedural geometry is direct 128 drawing. Legacy metrics downsample native128 only for comparable heuristic evaluation; object RGB template proxy not semantic accuracy. No deployment.")
    (out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n");print("URIA_V20_FINAL",json.dumps({k:v for k,v in report.items() if k!="generation_samples"},ensure_ascii=False),flush=True)
if __name__=="__main__":main()
