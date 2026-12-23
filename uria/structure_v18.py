"""V18: authentic artist-designed object icons, best V8 parent and V12 shape mentor. Third artist held out."""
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
from objects_v6 import TRAIN,HOLD,KINDS,POS,draw as object_draw,caption as object_caption
from robust_objects_v12 import draw as varied_object,caption as varied_caption
from icon_data import CLASSES as ICON_CLASSES,load_groups as icon_groups,image as icon_image,caption as icon_caption,HOLD as ICON_HOLD,POS as ICON_POS
from conditional_v2 import sha_file,diagnostic,summarize
from curriculum_v5 import choose,PROBES
from train import tensor_hash,to_png,PROMPTS
V8_SHA="01906019d9fd31cccce89d496926383379ad5e9b3474f582d35c255992ebfab4"
V12_SHA="896939d042296f84edee7cf9d6a6415ca8ebdb6c1075a53dccc52a474541a3cd"
SEED=1814831
V17_SHA="eb25db2b35c2e69ca4cb4ec8a8826ce97a0a5e4c940858f9558eddd566207838"
def load_v17(path):
    assert sha_file(path)==V17_SHA
    ck=torch.load(path,map_location="cpu",weights_only=True);assert ck["format"]=="uria-pixel-ddpm-x0-v17-native64" and ck["config"]==asdict(CFG) and ck["tokenizer"]==TOKENIZER
    m=Uria(CFG);m.load_state_dict(ck["weights"],strict=True)
    assert tensor_hash(m)=="6a378700723fa72ac9f1d9459393a360ae2aa6288920b63833cf7df769b0a18a"
    assert sum(p.numel() for p in m.parameters())==PARAMS
    return m
def load(path):
    assert sha_file(path)==V8_SHA
    ck=torch.load(path,map_location="cpu",weights_only=True)
    assert ck["format"]=="uria-pixel-ddpm-x0-v8-native64" and ck["config"]==asdict(CFG) and ck["tokenizer"]==TOKENIZER
    m=Uria(CFG);m.load_state_dict(ck["weights"],strict=True)
    assert tensor_hash(m)=="44a0c97bf43f801edc5da0da69a1e7d23603ee7f022b61af1d695c66a23e35c1"
    assert sum(p.numel() for p in m.parameters())==PARAMS
    return m
def geometry_teacher(path):
    assert sha_file(path)==V12_SHA
    ck=torch.load(path,map_location="cpu",weights_only=True);assert ck["format"]=="uria-pixel-ddpm-x0-v12-native64"
    m=Uria(CFG);m.load_state_dict(ck["weights"],strict=True);m.eval();m.requires_grad_(False)
    assert tensor_hash(m)=="5aea5617f58aaf817cdfb96b0a0fa667fdcab0ea702b7c672b92b02d6a6007bc"
    return m
def native_shape_caption(c,seed,canonical=False):
    if canonical:return " ".join(c)
    color,shape,pos=c;r=random.Random(seed);p={"слева":["слева","в левой части","с левой стороны"],"поцентру":["по центру","в центре","посередине"],"справа":["справа","в правой части","с правой стороны"]}[pos]
    phrase=color+" "+shape+" "+r.choice(p)
    return r.choice([phrase,"нарисуй "+phrase,"изобрази "+phrase,"покажи "+phrase,r.choice(p)+" "+color+" "+shape])
def replay_batch(step,b=2):
    assert b==2
    xs=[];labels=[];wrong=[];types=[];class_ids=[];pos_ids=[];color_ids=[];sameclass=[];samepos=[]
    cycle,slot=divmod(step,10);kind="shape" if slot in (0,4,8) else "scene" if slot==9 else "object"
    pair=None;shift=0;paired=kind!="scene"
    if kind=="object":
        oi=[1,2,3,5,6,7].index(slot);class_name=KINDS[(oi+cycle)%len(KINDS)];opts=sorted([c for c in TRAIN if c[0]==class_name],key=lambda c:POS.index(c[1]))
        if (cycle+slot)%2==0:
            pairs=[(u,v) for u in opts for v in opts if u!=v];pair=pairs[cycle%len(pairs)];shift=(POS.index(pair[1][1])-POS.index(pair[0][1]))*15
        else:
            c=opts[cycle%len(opts)];pair=(c,c)
        assert all(c in TRAIN and c not in HOLD for c in pair)
    for j in range(2):
        seed=(SEED<<24)+step*2+j+700000000;k=step*2+j
        if kind=="shape":
            combo=choose(SHAPE_TRAIN,step,15000);x=shape_draw(combo,(SEED<<24)+step+710000000,64);text=native_shape_caption(combo,seed,canonical=j==0);negative=text
            color,sh,pos=combo;class_ids.append(("круг","квадрат","треугольник").index(sh)+5);pos_ids.append(("слева","поцентру","справа").index(pos));color_ids.append(("красный","зелёный","синий","жёлтый").index(color));sameclass.append(tokenize(text));samepos.append(tokenize(text))
        elif kind=="object":
            combo=pair[j];image_seed=(SEED<<24)+step+720000000
            # Half old target style for retention, half revised icon variations. Both paired images use same seed.
            x=varied_object(combo,image_seed) if cycle%2 else object_draw(combo,image_seed);text=varied_caption(combo,seed,canonical=j==0)
            class_ids.append(KINDS.index(combo[0]));pos_ids.append(POS.index(combo[1]));color_ids.append(-1)
            other_pos=sorted(c for c in TRAIN if c[0]==combo[0] and c[1]!=combo[1]);other_kind=sorted(c for c in TRAIN if c[0]!=combo[0] and c[1]==combo[1])
            sameclass.append(tokenize(varied_caption(other_pos[k%len(other_pos)],seed+17)));samepos.append(tokenize(varied_caption(other_kind[k%len(other_kind)],seed+89)));negative=varied_caption(other_kind[k%len(other_kind)],seed+102)
        else:
            combo=choose(SCENE_TRAIN,k,16000);x=scene(combo,seed);text=scene_caption(combo,seed);negative=text
            class_ids.append(-1);pos_ids.append(-1);color_ids.append(-1);sameclass.append(tokenize(text));samepos.append(tokenize(text))
        xs.append(x);labels.append(tokenize(text));wrong.append(tokenize(negative));types.append(kind)
    return torch.stack(xs),torch.stack(labels),torch.stack(wrong),types,torch.tensor(class_ids),torch.tensor(pos_ids),torch.tensor(color_ids),torch.stack(sameclass),torch.stack(samepos),shift,paired
FOCUS=("зонт","книга")
def procedural_umbrella(pos,seed):
    # Training image only. No drawing/parser is called at inference.
    rng=random.Random(seed);im=Image.new("RGB",(64,64),(18,20,23));d=ImageDraw.Draw(im)
    x={"слева":17,"по центру":32,"справа":47}[pos]+rng.randint(-1,1);y=28+rng.randint(-2,2)
    w=rng.randint(12,15);h=rng.randint(11,14);width=rng.randint(3,4)
    colors=[(146,105,215),(218,77,91),(65,150,213),(224,166,63),(106,181,137)]
    c=rng.choice(colors);stem=rng.choice([(191,162,127),(215,205,185),(152,147,153)])
    d.line([(x,y-1),(x,y+13),(x+1,y+16),(x+4,y+17),(x+7,y+15)],fill=stem,width=width)
    d.pieslice((x-w,y-h,x+w,y+h),180,360,fill=c)
    d.polygon([(x-w,y),(x-w//2,y-2),(x,y),(x+w//2,y-2),(x+w,y),(x+w,y+1),(x-w,y+1)],fill=c)
    d.arc((x-w,y-h,x+w,y+h),180,360,fill=tuple(min(255,v+35) for v in c),width=1)
    return im

def icon_batch(step,data,seen):
    keys=list(ICON_CLASSES);cycle=step//3
    k=FOCUS[step%2];other=FOCUS[1-step%2]
    assert k!=other
    common=[p for p in ICON_POS if p!=ICON_HOLD[k] and p!=ICON_HOLD[other] and (k,p) not in HOLD and (other,p) not in HOLD]
    pos=common[cycle%len(common)]
    positions=[]
    seed=(SEED<<24)+step+900000000
    xs=[];labels=[];cls=[]
    for j,key in enumerate((k,other)):
        allowed=[p for p in ICON_POS if p!=ICON_HOLD[key] and (key,p) not in HOLD]
        this_pos=allowed[(cycle//3)%len(allowed)] if cycle%3==2 else pos
        positions.append(ICON_POS.index(this_pos))
        row,art=data[key]["train"][(cycle*2+j)%len(data[key]["train"])]
        if key!="зонт" or step%2!=0:seen.add(row["source"]+":"+row["asset"])
        im=procedural_umbrella(this_pos,seed) if key=="зонт" and step%2==0 else icon_image(art,this_pos,seed)
        xs.append(torch.from_numpy(np.asarray(im,dtype=np.float32).copy()).permute(2,0,1)/127.5-1)
        labels.append(tokenize(icon_caption(key,this_pos,seed,canonical=cycle%3!=0)))
        cls.append(-2-keys.index(key))
    lab=torch.stack(labels);assert not torch.equal(lab[0],lab[1])
    return torch.stack(xs),lab,lab.flip(0),["icon"]*2,torch.tensor(cls),torch.tensor(positions),torch.full((2,),-1),lab,lab,0,False
def batch(step,data,seen):
    cycle,slot=divmod(step,10)
    if slot in (1,3,5):return icon_batch(cycle*3+(1,3,5).index(slot),data,seen)
    mapped={0:0,2:4,4:1,6:2,7:3,8:5,9:6}[slot]
    return replay_batch(cycle*10+mapped)
def grouped_error(pred,target,mask):
    e=(pred-target).square().mean(1,keepdim=True)
    fg=(e*mask).sum((1,2,3))/mask.sum((1,2,3)).clamp_min(1)
    bg=(e*(1-mask)).sum((1,2,3))/(1-mask).sum((1,2,3)).clamp_min(1)
    return fg+.45*bg
def text_vec(m,tokens):
    mask=tokens.ne(0).unsqueeze(-1)
    return m.text((m.embed(tokens)*mask).sum(1)/mask.sum(1).clamp(min=1))
def handle_objective(pred,images,classes):
    # The umbrella handle is sparse, often <3% of all pixels. Normalize its
    # foreground reconstruction independently of canopy and background.
    ids=classes==(-2-list(ICON_CLASSES).index("зонт"))
    if not bool(ids.any()):return pred.new_zeros(())
    p=pred[ids];x=images[ids];fg=(x.max(1,keepdim=True).values>-.5).float()
    # Find upper and lower bounds from each training target, never from test images.
    ys=torch.arange(64,dtype=x.dtype)[None,None,:,None]
    upper=torch.where(fg>0,ys,torch.full_like(fg,64)).amin((1,2,3))
    lower=torch.where(fg>0,ys,torch.zeros_like(fg)).amax((1,2,3))
    cutoff=upper+.55*(lower-upper)
    low=(ys>=cutoff[:,None,None,None]).float()
    thin=fg*low
    # Protect thin structures separately, and encourage precisely localized occupancy.
    pixel=((p-x).abs()*thin).sum()/(thin.sum()*3).clamp_min(1)
    pocc=torch.sigmoid(10*(p.max(1,keepdim=True).values+.5))
    occ=((pocc-fg).abs()*thin).sum()/thin.sum().clamp_min(1)
    bg=low*(1-fg)
    ghost=(pocc*bg).sum()/bg.sum().clamp_min(1)
    return pixel+.45*occ+.3*ghost

def on_policy(m,images,labels,classes,bar,g,step):
    # Train on states generated by Uria's own current guided trajectory, never the clean target.
    # This fixes mismatch between forward-corrupted ground truth during training and own samples at inference.
    n=len(images);z=torch.randn(images.shape,generator=g);z[1]=z[0].clone()
    end=(700,400,150,0)[(step//10)%4]
    ts=[999,850] if end==700 else [999,650] if end==400 else [999,500] if end==150 else [999,350]
    with torch.no_grad():
        for i,t0 in enumerate(ts):
            next_t=ts[i+1] if i+1<len(ts) else end
            t=torch.full((n,),t0)
            u,c=m(torch.cat((z,z)),torch.cat((t,t)),torch.cat((torch.zeros_like(labels),labels))).chunk(2)
            x0=(u+2*(c-u)).clamp(-1,1);a=bar[t0];p=bar[next_t]
            noise=(z-a.sqrt()*x0)/(1-a).sqrt().clamp(min=1e-8);z=p.sqrt()*x0+(1-p).sqrt()*noise
    t=torch.full((n,),end)
    # Detach unconditional branch so new concepts cannot erase its global distribution.
    with torch.no_grad():u=m(z,t,torch.zeros_like(labels))
    c=m(z,t,labels);out=(u+2*(c-u)).clamp(-1,1)
    mask=(images.max(1,keepdim=True).values>-.5).float()
    coarse=F.l1_loss(F.avg_pool2d(out,4),F.avg_pool2d(images,4))
    foreground=((out-images).abs()*mask).sum()/((mask.sum()*3).clamp_min(1))
    background=((out-images).abs()*(1-mask)).sum()/(((1-mask).sum()*3).clamp_min(1))
    silhouette=F.l1_loss(F.avg_pool2d(torch.sigmoid(7*(out.max(1,keepdim=True).values+.5)),4),F.avg_pool2d(mask,4))
    separation=F.l1_loss(F.avg_pool2d(out[0:1]-out[1:2],4),F.avg_pool2d(images[0:1]-images[1:2],4))
    return coarse+.6*foreground+.4*background+.5*silhouette+.5*separation+1.6*handle_objective(out,images,classes)
def loss(m,heads,mentor,anchor,images,labels,wrong,types,classes,positions,colors,sameclass,samepos,shift,paired,bar,g,step):
    full_labels=labels
    b=len(images);r=torch.rand(b,generator=g)
    t=torch.where(r<.2,torch.randint(0,200,(b,),generator=g),torch.where(r<.35,torch.randint(200,650,(b,),generator=g),torch.randint(650,1000,(b,),generator=g)))
    eps=torch.randn(images.shape,generator=g)
    if paired:
        # Both views have the same object and same underlying noise in corresponding pixels.
        # Roll only noise, not rendered images. Valid region excludes wrapped columns.
        t[1]=t[0]
        if step%2==0:t[:]=torch.randint(650,1000,(1,),generator=g)
        eps[1]=torch.roll(eps[0],shifts=shift,dims=-1)
    hard=types[0]=="icon"
    if hard:
        # Exact same noise, same position, two distinct class captions.
        # At 750..999 the denoiser cannot infer class from the image alone.
        t[:]=torch.randint(750,1000,(1,),generator=g)
        eps[1]=eps[0].clone()
    a=bar[t,None,None,None];x=a.sqrt()*images+(1-a).sqrt()*eps
    drop=torch.rand(b,generator=g)<.10
    if hard and step%5!=0:drop[:]=False
    labels=labels.clone();labels[drop]=0
    pred=m(x,t,labels);obj=torch.tensor([k in ("object","icon") for k in types],dtype=torch.bool)
    foreground=(images.max(1,keepdim=True).values>-.33).float()
    # Shape/object foreground contribution is normalized by its actual area, preventing tiny details vanishing.
    normal=(pred-images).square().mean((1,2,3));gerr=grouped_error(pred,images,foreground)
    is_scene=torch.tensor([k=="scene" for k in types]);is_shape=torch.tensor([k=="shape" for k in types])
    pix=torch.where(is_scene,normal,torch.where(is_shape,.5*normal+.5*gerr,gerr)).mean()
    is_icon=classes<=-2;extra=pix.new_zeros(())
    if bool(is_icon.any()):
        pp=pred[is_icon];tt=images[is_icon];fg=(tt.mean(1,keepdim=True)>-.5).float()
        pix=((pp-tt).abs()*(1+1.5*fg)).mean()
        extra=.7*F.l1_loss(F.avg_pool2d(pp,4),F.avg_pool2d(tt,4))+.6*F.l1_loss(F.avg_pool2d(pp,8),F.avg_pool2d(tt,8))
        # Coarse silhouette and relative class difference, preserving distinct target shapes.
        pm=F.avg_pool2d(torch.sigmoid(7*(pp.max(1,keepdim=True).values+.5)),4)
        tm=F.avg_pool2d((tt.max(1,keepdim=True).values>-.5).float(),4)
        extra=extra+.6*F.l1_loss(pm,tm)
        if not bool(drop.any()):
            extra=extra+.5*F.l1_loss(F.avg_pool2d(pp[:1]-pp[1:],4),F.avg_pool2d(tt[:1]-tt[1:],4))
    dx_t=images[:,:,:,1:]-images[:,:,:,:-1];dy_t=images[:,:,1:,:]-images[:,:,:-1,:]
    dx=(pred[:,:,:,1:]-pred[:,:,:,:-1]-dx_t).abs();dy=(pred[:,:,1:,:]-pred[:,:,:-1,:]-dy_t).abs()
    # Upweight supervised boundaries and internal edges, especially small distinct roof/trunk/snow/rays.
    edge=(dx*(1+5*dx_t.abs())).mean()+(dy*(1+5*dy_t.abs())).mean()
    rank=pix.new_zeros(())
    ids=obj & (~drop) & (t>=450) & (wrong!=labels).any(1)
    if (hard or step%2==0) and bool(ids.any()):
        neg=m(x[ids],t[ids],wrong[ids]);wrong_err=grouped_error(neg,images[ids],foreground[ids])
        # bounded margin on correctly conditioned reconstruction, not arbitrary divergence.
        rank=F.relu(.18+gerr[ids]-wrong_err).mean()
        if hard:
            target=F.avg_pool2d(images[ids],4)
            right=(F.avg_pool2d(pred[ids],4)-target).abs().mean((1,2,3))
            bad=(F.avg_pool2d(neg,4)-target).abs().mean((1,2,3))
            rank=rank+F.relu(.08+right-bad).mean()
    # Training-only auxiliary heads; never invoked at inference. The existing text
    # vector itself learns separable class and position components from known labels.
    valid=classes>=0;aux=pix.new_zeros(())
    if bool(valid.any()):
        f=text_vec(m,full_labels[valid]);c,p=f.chunk(2,dim=-1)
        aux=.035*F.cross_entropy(heads[0](c),classes[valid])+.035*F.cross_entropy(heads[1](p),positions[valid])
        obj_ids=(classes[valid]<5)
        if bool(obj_ids.any()):
            ca=text_vec(m,sameclass[valid][obj_ids])[:,:96]
            po=text_vec(m,samepos[valid][obj_ids])[:,96:]
            aux=aux+.02*(1-F.cosine_similarity(c[obj_ids],ca).mean())+.02*(1-F.cosine_similarity(p[obj_ids],po).mean())
        col=colors[valid]>=0
        if bool(col.any()):aux=aux+.02*F.cross_entropy(heads[2](c[col]),colors[valid][col])
    if bool(is_icon.any()):
        f=text_vec(m,full_labels[is_icon]);aux=aux+.06*F.cross_entropy(heads[3](f),-2-classes[is_icon])+.03*F.cross_entropy(heads[1](f[:,96:]),positions[is_icon])
    equiv=pix.new_zeros(())
    if paired and not bool(drop.any()):
        # Align the predictions, explicitly discount wrapped borders, weight object contour.
        p0=torch.roll(pred[0],shifts=shift,dims=-1);mask=torch.ones((1,64,64))
        if shift>0:mask[:,:,:shift]=0
        elif shift<0:mask[:,:,shift:]=0
        true0=torch.roll(images[0],shifts=shift,dims=-1)
        # Exact paired target alignment in overlap; ignore any pixels with clipping artifacts.
        same=(true0-images[1]).abs().max(0,keepdim=True).values<.02
        w=mask*same*(1+3*foreground[1]);equiv=((p0-pred[1]).abs().mean(0,keepdim=True)*w).sum()/w.sum().clamp_min(1)
    teacher_loss=pix.new_zeros(())
    # Geometry mentor on known shape training examples, V8 own anchor only on canonical object card/scene.
    if types[0]=="shape":
        with torch.no_grad():target=mentor(x[:1],t[:1],labels[:1])
        teacher_loss=.25*F.mse_loss(pred[:1],target)
    elif types[0]=="object":
        with torch.no_grad():target=anchor(x[:1],t[:1],labels[:1])
        teacher_loss=.7*F.mse_loss(pred[:1],target)
    elif types[0]=="scene":
        with torch.no_grad():target=anchor(x,t,labels)
        teacher_loss=.20*F.mse_loss(pred,target)
    op=on_policy(m,images,full_labels,classes,bar,g,step) if hard else pix.new_zeros(())
    handle=handle_objective(pred,images,classes) if hard else pix.new_zeros(())
    return pix+1.5*handle+(.30 if bool(is_icon.any()) else .45)*edge+(.85 if hard else .20)*rank+aux+.45*equiv+teacher_loss+extra+1.4*op,rank.detach(),aux.detach(),equiv.detach(),teacher_loss.detach(),op.detach()
def diagnostic_object(img,expected):
    """Fixed independent synthetic reference templates; pixel similarity proxy, not a learned recognition model."""
    a=np.asarray(img,dtype=np.float32)/255
    distances={}
    for k in KINDS:
        for pos in POS:
            refs=[]
            for j in range(3):
                ref=object_draw((k,pos),98765431+j)
                r=(ref.permute(1,2,0).numpy()+1)/2
                refs.append(float(np.abs(a-r).mean()))
            distances[(k,pos)]=min(refs)
    best=min(distances,key=distances.get)
    return dict(predicted_kind=best[0],predicted_position=best[1],kind_ok=best[0]==expected[0],position_ok=best[1]==expected[1],mean_rgb_mae=distances[best],expected_rgb_mae=distances[expected])
def previews(m,old,out,prior):
    baseline_report=json.loads((prior/"report.json").read_text())
    assert baseline_report["parent_checkpoint_sha256"]==V8_SHA and baseline_report["saved_checkpoint_sha256"]==V12_SHA
    shapes=[];objects=[];template_rows=[]
    for seed in (701,702):
        for i,(prompt,label) in enumerate(PROMPTS):
            p1=f"v8-shape-{seed}-{i+1:02d}.png";p2=f"v18-shape-{seed}-{i+1:02d}.png";before=Image.open(prior/p1).convert("RGB");after=to_png(sample(m,tokenize(prompt)[None],seed=seed)[0]);before.save(out/p1);after.save(out/p2)
            v3file=f"v3-shape-{seed}-{i+1:02d}.png";v3=Image.open(prior/v3file).convert("RGB");v3.save(out/v3file)
            shapes.append(dict(prompt=prompt,label=label,heldout=i>=4,seed=seed,v3=v3file,v3_diagnostic=diagnostic(v3,prompt),before=p1,after=p2,before_diagnostic=diagnostic(before.resize((32,32),Image.Resampling.NEAREST),prompt),after_diagnostic=diagnostic(after.resize((32,32),Image.Resampling.NEAREST),prompt)))
        for i,(prompt,label,kind) in enumerate(PROBES):
            p1=f"v8-object-{seed}-{i+1:02d}.png";p2=f"v18-object-{seed}-{i+1:02d}.png";before=Image.open(prior/p1).convert("RGB");after=to_png(sample(m,tokenize(prompt)[None],seed=seed)[0]);before.save(out/p1);after.save(out/p2)
            objects.append(dict(prompt=prompt,label=label,kind=kind,heldout="*" in label,seed=seed,before=p1,after=p2))
        # Objective template proxy on all 15 class-position combinations, both seeds.
        for k in KINDS:
            for pos in POS:
                prompt=k+" "+pos;ix=len(template_rows);f1=f"template-v8-{ix:02d}.png";f2=f"template-v18-{ix:02d}.png";before=Image.open(prior/f1).convert("RGB");after=to_png(sample(m,tokenize(prompt)[None],seed=seed)[0]);before.save(out/f1);after.save(out/f2)
                template_rows.append(dict(prompt=prompt,seed=seed,heldout=(k,pos) in HOLD,before=f1,after=f2,before_diagnostic=diagnostic_object(before,(k,pos)),after_diagnostic=diagnostic_object(after,(k,pos))))
    def grid(rows,n,name,header,three=False):
        pitch=590 if three else 410;g=Image.new("RGB",(1040,((n+3)//4)*pitch+50),(20,24,28));d=ImageDraw.Draw(g);font=ImageFont.truetype("DejaVuSans.ttf",14);title=ImageFont.truetype("DejaVuSans-Bold.ttf",20);d.text((12,8),header,font=title,fill=(235,240,240))
        for i,r in enumerate(rows[:n]):
            x=i%4*260;y=i//4*pitch+42;d.text((x+9,y),r["label"],font=font,fill=(151,230,202))
            for j,k in enumerate(("v3","before","after") if three else ("before","after")):d.text((x+5,y+30+j*185),("V3","V8","V18")[j] if three else ("V8","V18")[j],font=font,fill=(220,220,220));g.paste(Image.open(out/r[k]).resize((176,176),Image.Resampling.NEAREST),(x+66,y+23+j*185))
        g.save(out/name)
    grid(shapes,8,"uria-v18-shapes.png","URIA V3 32px vs V8/V18 64px / SHAPE RETENTION / SEED701",True)
    grid(objects,len(PROBES),"uria-v18-objects.png","URIA V8 vs V18 / RAW 64px OBJECTS / SEED701 / * HELD-OUT")
    stress=[]
    # Exact novel phrasing independent of training caption patterns; unknown concepts never used in training.
    probes=[
      ("в правой половине кадра растёт зелёное деревце","дерево","справа"),
      ("пусть слева будет заснеженная вершина","гора","слева"),
      ("справа виднеется маленький жилой домик","дом","справа"),
      ("прямо в середине цветёт японская сакура","сакура","по центру"),
      ("посередине сияет жёлтый солнечный диск","солнце","по центру"),
      ("поставь домик у левого края картинки","дом","слева"),
      ("розовое цветущее дерево у правого края","сакура","справа"),
      ("обычное дерево в середине изображения","дерево","по центру"),
      ("зонт с ручкой посередине","unknown","по центру"),
      ("кошка сидит слева","unknown","слева"),
      ("дом на берегу озера на закате","scene","по центру"),
      ("фжк пцш вжз кхщ","unknown","по центру")]
    for i,(prompt,k,pos) in enumerate(probes):
        p1=f"v8-stress-{i+1:02d}.png";p2=f"v18-stress-{i+1:02d}.png";before=Image.open(prior/p1).convert("RGB");after=to_png(sample(m,tokenize(prompt)[None],seed=703)[0]);before.save(out/p1);after.save(out/p2)
        stress.append(dict(prompt=prompt,label=prompt,kind=k,position=pos,seed=703,heldout=(k,pos) in HOLD,before=p1,after=p2,before_diagnostic=diagnostic_object(before,(k,pos)) if k in KINDS else None,after_diagnostic=diagnostic_object(after,(k,pos)) if k in KINDS else None))
    # Wider text-friendly stress panel, actual same seed results only.
    g=Image.new("RGB",(1560,1350),(20,24,28));d=ImageDraw.Draw(g);font=ImageFont.truetype("DejaVuSans.ttf",16);title=ImageFont.truetype("DejaVuSans-Bold.ttf",24);d.text((12,8),"URIA V8 vs V18 / RAW 64px / NEW PHRASES & UNKNOWN CONCEPTS / SEED703",font=title,fill=(235,240,240))
    for i,r in enumerate(stress):
        x=i%4*390;y=i//4*425+42
        line="";lines=[]
        for w in r["prompt"].split():
            trial=(line+" "+w).strip()
            if d.textlength(trial,font=font)>370 and line:lines.append(line);line=w
            else:line=trial
        if line:lines.append(line)
        for j,ln in enumerate(lines[:2]):d.text((x+10,y+j*20),ln,font=font,fill=(151,230,202))
        for j,k in enumerate(("before","after")):d.text((x+10,y+50+j*180),("V8","V18")[j],font=font,fill=(220,220,220));g.paste(Image.open(out/r[k]).resize((160,160),Image.Resampling.NEAREST),(x+206,y+44+j*180))
    g.save(out/"uria-v18-stress.png")
    return shapes,objects,template_rows,stress
def object_summary(rows):
    out={}
    for ver in ("before","after"):
        out[ver]={}
        for label,group in (("all",rows),("heldout",[r for r in rows if r["heldout"]])):
            a=[r[ver+"_diagnostic"] for r in group];out[ver][label]={"n":len(a),"kind_ok":sum(x["kind_ok"] for x in a),"position_ok":sum(x["position_ok"] for x in a),"both":sum(x["kind_ok"] and x["position_ok"] for x in a),"mean_expected_mae":sum(x["expected_rgb_mae"] for x in a)/len(a)}
    return out
def icon_proxy(im,expected,pos,data):
    a=np.asarray(im,dtype=np.float32)/255;fg=(a.max(2)>.23);ys,xs=np.where(fg)
    center=float(xs.mean()) if len(xs) else -1
    inferred="слева" if 0<=center<25 else "по центру" if center<40 and center>=25 else "справа" if center>=40 else "empty"
    ds={}
    for k,g in data.items():
        ds[k]=min(float(np.abs(a-np.asarray(icon_image(ref,pos),dtype=np.float32)/255).mean()) for _,ref in g["heldout"])
    pred=min(ds,key=ds.get)
    # This is source-disjoint RGB similarity, not a learned recognition/classification score.
    nearest_train=min((float(np.abs(a-np.asarray(icon_image(ref,p),dtype=np.float32)/255).mean()),k,r["source"]+":"+r["asset"]) for k,g in data.items() for r,ref in g["train"] for p in ICON_POS)
    return dict(predicted=pred,expected=expected,inferred_position=inferred,expected_position=pos,class_ok=pred==expected,position_ok=inferred==pos,both=pred==expected and inferred==pos and len(xs)>20,expected_mae=ds[expected],nearest_train_mae=nearest_train[0],nearest_train_asset=nearest_train[2],foreground_pixels=len(xs))
def icon_previews(m,old,data,out):
    rows=[];keys=list(ICON_CLASSES)
    for seed in (701,702):
        for k in keys:
            allowed=[q for q in ICON_POS if q!=ICON_HOLD[k] and (k,q) not in HOLD];positions=(allowed[0],ICON_HOLD[k])
            for pos in positions:
                prompt=icon_caption(k,pos,7,canonical=True)
                before=to_png(sample(old,tokenize(prompt)[None],seed=seed)[0]);after=to_png(sample(m,tokenize(prompt)[None],seed=seed)[0])
                n=len(rows);p1=f"v8-icon-{n:02d}.png";p2=f"v18-icon-{n:02d}.png";ref=f"heldout-icon-{n:02d}.png";before.save(out/p1);after.save(out/p2)
                meta,asset=data[k]["heldout"][0];icon_image(asset,pos).save(out/ref)
                rows.append(dict(prompt=prompt,label=k,position=pos,heldout=pos==ICON_HOLD[k],seed=seed,before=p1,after=p2,reference=ref,reference_source=meta["source"],reference_url=meta["url"],before_diagnostic=icon_proxy(before,k,pos,data),after_diagnostic=icon_proxy(after,k,pos,data)))
    # Show canonical and heldout positions for one seed; artist-heldout references explicitly separate.
    g=Image.new("RGB",(1560,1810),(20,24,28));d=ImageDraw.Draw(g);font=ImageFont.truetype("DejaVuSans.ttf",16);title=ImageFont.truetype("DejaVuSans-Bold.ttf",24);d.text((12,8),"URIA V8 vs V18 / RAW 64px / held-out artist references (MIT)",font=title,fill=(235,240,240))
    for i,r in enumerate(rows[:18]):
        x=i%6*260;y=i//6*580+45;d.text((x+10,y),r["label"]+" "+r["position"]+(" *" if r["heldout"] else ""),font=font,fill=(151,230,202))
        for j,(fn,cap) in enumerate(((r["reference"],"Heldout artist"),(r["before"],"V8"),(r["after"],"V18"))):
            yy=y+27+j*173;d.text((x+7,yy+7),cap,font=font,fill=(220,220,220));g.paste(Image.open(out/fn).resize((148,148),Image.Resampling.NEAREST),(x+105,yy))
    d.text((14,1780),"Heldout source: Microsoft Fluent Emoji, MIT; rasterized. V8/V18 generated from Gaussian noise.",font=font,fill=(200,220,215));g.save(out/"uria-v18-icons.png")
    summary={}
    for k in ("before","after"):
        summary[k]={"count":len(rows),"source_disjoint_class_position_proxy":sum(x[k+"_diagnostic"]["both"] for x in rows),"heldout_position_both":sum(x[k+"_diagnostic"]["both"] for x in rows if x["heldout"]),"mean_nearest_train_mae":sum(x[k+"_diagnostic"]["nearest_train_mae"] for x in rows)/len(rows)}
    # Independently worded known/unknown concepts, raw visual only, seed703.
    probes=["в правой части цветной значок автомобиля","изобрази цветной зонтик посередине","значок яблочка в левой части","иконка закрытой книжки справа","покажи цветок по центру","иконка кота слева","иконка велосипеда справа","японский лес с сакурами"]
    tests=[]
    for i,prompt in enumerate(probes):
        before=to_png(sample(old,tokenize(prompt)[None],seed=703)[0]);after=to_png(sample(m,tokenize(prompt)[None],seed=703)[0]);p1=f"v8-icon-stress-{i}.png";p2=f"v18-icon-stress-{i}.png";before.save(out/p1);after.save(out/p2);tests.append(dict(prompt=prompt,before=p1,after=p2,seed=703))
    return rows,summary,tests
def main():
    p=argparse.ArgumentParser();p.add_argument("--v8",required=True);p.add_argument("--v17",required=True);p.add_argument("--v12",required=True);p.add_argument("--icons",required=True);p.add_argument("--out",required=True);p.add_argument("--prior-images");p.add_argument("--steps",type=int,default=1600);p.add_argument("--threads",type=int,default=2);p.add_argument("--smoke",action="store_true");a=p.parse_args()
    assert 1<=a.steps<=1600 and 1<=a.threads<=4
    torch.set_num_threads(a.threads);torch.manual_seed(SEED);torch.use_deterministic_algorithms(True,warn_only=True)
    data=icon_groups(a.icons);seen=set();m=load_v17(a.v17);anchor=load(a.v8);anchor.eval();anchor.requires_grad_(False);mentor=geometry_teacher(a.v12);start_hash=tensor_hash(m);start=time.monotonic();bar=schedule(CFG);g=torch.Generator().manual_seed(SEED)
    heads=torch.nn.ModuleList([torch.nn.Linear(96,8),torch.nn.Linear(96,3),torch.nn.Linear(96,4),torch.nn.Linear(192,9)]);opt=torch.optim.AdamW(list(m.parameters())+list(heads.parameters()),lr=6e-5,foreach=False);logs=[];ranks=[];auxs=[];equivs=[];teachers=[];policies=[];n=6 if a.smoke else a.steps;counts=dict(shape=0,object=0,scene=0,icon=0)
    for s in range(n):
        m.train();x,t,w,kinds,cl,po,co,sc,sp,shift,paired=batch(s,data,seen);opt.zero_grad(set_to_none=True);l,r,aux,equiv,teacher,policy=loss(m,heads,mentor,anchor,x,t,w,kinds,cl,po,co,sc,sp,shift,paired,bar,g,s);l.backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters())+list(heads.parameters()),1,error_if_nonfinite=True);opt.step();logs.append(float(l.detach()));ranks.append(float(r));auxs.append(float(aux));equivs.append(float(equiv));teachers.append(float(teacher));policies.append(float(policy))
        for k in kinds:counts[k]+=1
        if (s+1)%100==0 or s+1==n:print("URIA_V18",s+1,n,"loss",sum(logs[-100:])/len(logs[-100:]),"rank",sum(ranks[-100:])/len(ranks[-100:]),"sec",time.monotonic()-start,flush=True)
    train_seconds=time.monotonic()-start;assert tensor_hash(m)!=start_hash
    if a.smoke:
        x,lab,_,_,cl,*_=icon_batch(0,data,seen)
        assert float(handle_objective(torch.zeros_like(x),x,cl))>0
        assert any(ranks[i]>0 for i in range(1,n,2)), "hard icon ranking did not execute"
        assert all(policies[i]>0 for i in (1,3,5)), "on-policy trajectory objective did not execute"
        z=sample(m,tokenize("цветущее дерево сакуры справа")[None],steps=4);assert torch.isfinite(z).all() and z.shape==(1,3,64,64)
        print("V18_SMOKE",PARAMS,"native",list(z.shape),"counts",counts,"rank",sum(ranks),"aux",sum(auxs),"equiv",sum(equivs),"teacher",sum(teachers),"on_policy",sum(policies),flush=True);return
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False);del opt;old=load(a.v8)
    path=out/"uria-21m-v18-icons-fp16.pt";final_hash=tensor_hash(m)
    torch.save(dict(format="uria-pixel-ddpm-x0-v18-native64",model="Synthesis Uria V18 compact native64 on-policy icons",origin="continued_verified_own_V17_with_V8_replay",config=asdict(CFG),weights={k:v.detach().cpu().half() for k,v in m.state_dict().items()},tokenizer=TOKENIZER,training_steps=n,previous_checkpoint_sha256=V17_SHA,geometry_teacher_sha256=V12_SHA),path)
    m.load_state_dict(torch.load(path,weights_only=True,map_location="cpu")["weights"])
    shapes,objects,templates,stress=previews(m,old,out,Path(a.prior_images));icons,icon_summary,icon_stress=icon_previews(m,old,data,out);summary={}
    # New independent paraphrases/seed, not selected from training. Actual model outputs only.
    v17=load_v17(a.v17)
    umbrella_stress=[]
    prompts=("изобрази раскрытый зонтик с загнутой ручкой в середине","с правой стороны покажи открытый зонт от дождя","слева поставь зонтик с длинной ручкой","в центре рисунка закрытая книга")
    grid=Image.new("RGB",(1040,480),(20,24,28));d=ImageDraw.Draw(grid);font=ImageFont.truetype("DejaVuSans.ttf",15)
    for i,prompt in enumerate(prompts):
        x=i*260;ss=prompt.split();line="";lines=[]
        for w in ss:
            z=(line+" "+w).strip()
            if d.textlength(z,font=font)>248 and line:lines.append(line);line=w
            else:line=z
        lines.append(line)
        for j,l in enumerate(lines[:3]):d.text((x+5,3+j*18),l,font=font,fill="white")
        files=[]
        for j,model in enumerate((v17,m)):
            im=to_png(sample(model,tokenize(prompt)[None],seed=704)[0]);name=f"v{17+j}-umbrella-stress-{i}.png";im.save(out/name);files.append(name)
            grid.paste(im.resize((176,176),Image.Resampling.NEAREST),(x+40,65+j*195));d.text((x+5,65+j*195),f"V{17+j}",font=font,fill="white")
        umbrella_stress.append(dict(prompt=prompt,seed=704,before=files[0],after=files[1]))
    grid.save(out/"uria-v18-umbrella-stress.png")
    for k in ("v3","before","after"):summary[k]=summarize([dict(heldout=x["heldout"],diagnostic=x[k+"_diagnostic"]) for x in shapes])
    report=dict(model="Uria V18 native64 thin-handle structural candidate",parameters=PARAMS,config=asdict(CFG),tokenizer=TOKENIZER,parent_checkpoint_sha256=V17_SHA,old_object_anchor_sha256=V8_SHA,geometry_teacher_sha256=V12_SHA,start_weights_sha=start_hash,trained_fp32_weights_sha=final_hash,saved_checkpoint_sha256=sha_file(path),reloaded_fp16_as_fp32_weights_sha=tensor_hash(m),checkpoint_bytes=path.stat().st_size,training_steps=n,batch=2,training_images_seen=n*2,counts=counts,training_seed=SEED,training_object_combos=len(TRAIN),heldout_object_combinations=sorted(HOLD),optimizer_state_saved=False,train_seconds=train_seconds,total_seconds=time.monotonic()-start,loss_first=logs[0],loss_last=logs[-1],rank_mean=sum(ranks)/len(ranks),aux_mean=sum(auxs)/len(auxs),equivariance_mean=sum(equivs)/len(equivs),teacher_loss_mean=sum(teachers)/len(teachers),training_only_auxiliary_heads=8*96+8+3*96+3+4*96+4+192*9+9,icon_unique_source_assets_seen=len(seen),focus_classes=FOCUS,hard_icon_rank_nonzero_steps=sum(r>0 for r,k in zip(ranks,policies) if k>0),on_policy_steps=sum(x>0 for x in policies),on_policy_loss_mean=sum(policies)/max(1,sum(x>0 for x in policies)),icon_source_counts={k:{s:len(v) for s,v in rows.items()} for k,rows in data.items()},icon_source_manifest=json.loads((Path(a.icons)/"manifest.json").read_text()),icon_diagnostics=icon_summary,icon_samples=icons,icon_stress_samples=icon_stress,umbrella_independent_stress=umbrella_stress,v8_baseline_provenance="V12 verified same-seed raw archive (run 51217424883), new icon prompts regenerated from exact V8",shape_diagnostics=summary,object_template_diagnostics=object_summary(templates),shape_samples=shapes,object_samples=objects,template_samples=templates,stress_samples=stress,stress_known_proxy={k:{"count":sum(x[k+"_diagnostic"] is not None for x in stress),"both":sum(x[k+"_diagnostic"]["kind_ok"] and x[k+"_diagnostic"]["position_ok"] for x in stress if x[k+"_diagnostic"] is not None)} for k in ("before","after")},peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,limitations="Template RGB similarity is a rough transparent proxy using synthetic references; cannot establish real object understanding. Inspect raw images. No automatic promotion.")
    (out/"report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print("URIA_V18_FINAL",json.dumps({k:v for k,v in report.items() if not k.endswith("samples")},ensure_ascii=False),flush=True)
if __name__=="__main__":main()
