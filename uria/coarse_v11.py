"""V11: simple high-contrast authentic human sketches, multiscale ink loss, V8 replay anchor."""
import argparse,json,time,random,resource
from dataclasses import asdict
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import torch
from torch.nn import functional as F
from uria import Uria,schedule
from native64 import CFG,PARAMS,sample
from quickdraw_data import CLASSES as SKETCH_CLASSES,records,raster,caption as sketch_caption
from scene_v4 import TOKENIZER,tokenize,TRAIN as SCENE_TRAIN,scene,caption as scene_caption,shape_caption
from shapes import TRAIN as SHAPE_TRAIN,draw as shape_draw
from objects_v6 import TRAIN,HOLD,KINDS,POS,draw as object_draw,caption as object_caption
from conditional_v2 import sha_file,diagnostic,summarize
from curriculum_v5 import choose,PROBES
from train import tensor_hash,to_png,PROMPTS
V10_SHA="8f21238a11157bc5f390116ed4f3e65e554fd1bc5b4fa01e61e7ceab69a9a722"
V8_SHA="01906019d9fd31cccce89d496926383379ad5e9b3474f582d35c255992ebfab4"
SEED=1110391
def load(path):
    assert sha_file(path)==V10_SHA
    ck=torch.load(path,map_location="cpu",weights_only=True)
    assert ck["format"]=="uria-pixel-ddpm-x0-v10-native64" and ck["config"]==asdict(CFG) and ck["tokenizer"]==TOKENIZER
    m=Uria(CFG);m.load_state_dict(ck["weights"],strict=True)
    assert tensor_hash(m)=="b14266f386fff44e41cc5714f33375d0de8c342b5201a4232482447847a2fc80"
    assert sum(p.numel() for p in m.parameters())==PARAMS
    return m
def anchor_load(path):
    assert sha_file(path)==V8_SHA
    ck=torch.load(path,map_location="cpu",weights_only=True);assert ck["format"]=="uria-pixel-ddpm-x0-v8-native64"
    m=Uria(CFG);m.load_state_dict(ck["weights"],strict=True);m.eval();m.requires_grad_(False)
    assert tensor_hash(m)=="44a0c97bf43f801edc5da0da69a1e7d23603ee7f022b61af1d695c66a23e35c1"
    return m
def simple_records(groups):
    return {name:[r for r in rows["generator"] if len(r[1])<=8 and sum(len(st[0]) for st in r[1])<=65] for name,rows in groups.items()}
def coarse_raster(strokes,seed=None):
    # Authentic stroke paths; only scale/translate and use thinner, high-contrast black lines.
    pts=[(x,y) for xs,ys in strokes for x,y in zip(xs,ys)];lo=np.min(pts,axis=0);hi=np.max(pts,axis=0)
    rng=random.Random(seed if seed is not None else 0);scale=(100+rng.randint(-6,6))/max(1.,float(max(hi-lo)));center=(lo+hi)/2
    im=Image.new("L",(128,128),255);d=ImageDraw.Draw(im);width=3+rng.randint(0,1);jx=rng.randint(-3,3);jy=rng.randint(-3,3)
    for xs,ys in strokes:
        coords=[((x-center[0])*scale+64+jx,(y-center[1])*scale+64+jy) for x,y in zip(xs,ys)]
        if len(coords)>1:d.line(coords,fill=0,width=width,joint="curve")
        else:
            x,y=coords[0];d.ellipse((x-width/2,y-width/2,x+width/2,y+width/2),fill=0)
    return im.resize((64,64),Image.Resampling.LANCZOS).convert("RGB")
def train_critic(groups,smoke=False):
    # Training-only classifier uses generator IDs ONLY. Independent judge never used to optimize Uria.
    torch.manual_seed(SEED+9)
    net=torch.nn.Sequential(torch.nn.Conv2d(1,16,5,padding=2),torch.nn.ReLU(),torch.nn.MaxPool2d(2),torch.nn.Conv2d(16,32,3,padding=1),torch.nn.ReLU(),torch.nn.MaxPool2d(2),torch.nn.Conv2d(32,48,3,padding=1),torch.nn.ReLU(),torch.nn.MaxPool2d(2),torch.nn.Flatten(),torch.nn.Linear(48*4*4,len(SKETCH_CLASSES)))
    xs=[];ys=[]
    for j,(name,rows) in enumerate(groups.items()):
        for key,strokes in rows[:(16 if smoke else 350)]:
            xs.append(1-np.asarray(coarse_raster(strokes).convert("L"),dtype=np.float32)/255);ys.append(j)
    x=F.interpolate(torch.from_numpy(np.stack(xs))[:,None],size=(32,32),mode="bilinear",align_corners=False);y=torch.tensor(ys);opt=torch.optim.AdamW(net.parameters(),lr=.002)
    for epoch in range(1 if smoke else 6):
        for ids in torch.randperm(len(x)).split(64):
            opt.zero_grad(set_to_none=True);l=F.cross_entropy(net(x[ids]),y[ids]);l.backward();opt.step()
    net.eval();net.requires_grad_(False)
    with torch.no_grad():acc=float((net(x).argmax(1)==y).float().mean())
    print("V11_TRAIN_ONLY_CRITIC",len(x),"train accuracy",acc,flush=True)
    return net,dict(training_count=len(x),training_accuracy=acc,source="generator training IDs only, not independent judge")
def replay_batch(step,b=2):
    assert b==2
    xs=[];labels=[];wrong=[];types=[];class_ids=[];pos_ids=[];color_ids=[];sameclass=[];samepos=[]
    cycle,slot=divmod(step,10);kind="shape" if slot in (0,3,6,8) else "scene" if slot==9 else "object"
    pair=None;shift=0
    if kind=="object":
        # Five object steps per ten: each class once, then cycle position pairs.
        oi=[1,2,4,5,7].index(slot);class_name=KINDS[(oi+cycle)%len(KINDS)]
        opts=sorted([c for c in TRAIN if c[0]==class_name],key=lambda c:POS.index(c[1]))
        pairs=[(u,v) for u in opts for v in opts if u!=v]
        pair=pairs[cycle%len(pairs)]
        shift=(POS.index(pair[1][1])-POS.index(pair[0][1]))*15
        assert pair[0] not in HOLD and pair[1] not in HOLD
    for j in range(2):
        idx=step*2+j;seed=(SEED<<24)+idx+500000000;k=idx
        if kind=="shape":
            combo=choose(SHAPE_TRAIN,k,10000);x=shape_draw(combo,seed,64);text=shape_caption(combo,seed);negative=text
            color,sh,pos=combo;class_ids.append(("круг","квадрат","треугольник").index(sh)+5);pos_ids.append(("слева","поцентру","справа").index(pos));color_ids.append(("красный","зелёный","синий","жёлтый").index(color));sameclass.append(tokenize(text));samepos.append(tokenize(text))
        elif kind=="object":
            combo=pair[j];image_seed=(SEED<<24)+step+510000000
            x=object_draw(combo,image_seed);text=object_caption(combo,seed)
            class_ids.append(KINDS.index(combo[0]));pos_ids.append(POS.index(combo[1]));color_ids.append(-1)
            other_pos=pair[1-j];other_kind=sorted(c for c in TRAIN if c[0]!=combo[0] and c[1]==combo[1])
            sameclass.append(tokenize(object_caption(other_pos,seed+17)));samepos.append(tokenize(object_caption(other_kind[k%len(other_kind)],seed+89)))
            negative=object_caption(other_kind[k%len(other_kind)],seed+102)
        else:
            combo=choose(SCENE_TRAIN,k,12000);x=scene(combo,seed);text=scene_caption(combo,seed);negative=text
            class_ids.append(-1);pos_ids.append(-1);color_ids.append(-1);sameclass.append(tokenize(text));samepos.append(tokenize(text))
        xs.append(x);labels.append(tokenize(text));wrong.append(tokenize(negative));types.append(kind)
    return torch.stack(xs),torch.stack(labels),torch.stack(wrong),types,torch.tensor(class_ids),torch.tensor(pos_ids),torch.tensor(color_ids),torch.stack(sameclass),torch.stack(samepos),shift
def sketch_batch(step,groups,seen):
    xs=[];labels=[];wrong=[];types=[];names=list(SKETCH_CLASSES)
    for j in range(2):
        idx=step*2+j;seed=(SEED<<24)+idx+600000000;name=names[idx%len(names)]
        rr=groups[name];k=(idx//len(names)+320)%len(rr);key,strokes=rr[k];seen.add(key)
        im=coarse_raster(strokes,seed);x=torch.from_numpy(np.asarray(im,dtype=np.float32).copy()).permute(2,0,1)/127.5-1
        text=sketch_caption(name,seed);negative=sketch_caption(names[(idx+1)%len(names)],seed)
        xs.append(x);labels.append(tokenize(text));wrong.append(tokenize(negative));types.append("sketch")
    return torch.stack(xs),torch.stack(labels),torch.stack(wrong),types,torch.tensor([-2-((step*2+j)%len(names)) for j in range(2)]),torch.full((2,),-1),torch.full((2,),-1),torch.stack(labels),torch.stack(labels),0
def batch(step,groups,seen):
    cycle,slot=divmod(step,10)
    if slot in (1,3,5,7,9):return sketch_batch(cycle*5+(1,3,5,7,9).index(slot),groups,seen)
    # 3 shape, 2 paired object steps per cycle; anchor V8 on each replay type.
    mapped={0:0,2:3,4:6,6:1,8:5}[slot]
    return replay_batch(cycle*10+mapped)
def grouped_error(pred,target,mask):
    e=(pred-target).square().mean(1,keepdim=True)
    fg=(e*mask).sum((1,2,3))/mask.sum((1,2,3)).clamp_min(1)
    bg=(e*(1-mask)).sum((1,2,3))/(1-mask).sum((1,2,3)).clamp_min(1)
    return fg+.45*bg
def text_vec(m,tokens):
    mask=tokens.ne(0).unsqueeze(-1)
    return m.text((m.embed(tokens)*mask).sum(1)/mask.sum(1).clamp(min=1))
def loss(m,heads,anchor,critic,images,labels,wrong,types,classes,positions,colors,sameclass,samepos,shift,bar,g,step):
    full_labels=labels
    b=len(images);r=torch.rand(b,generator=g)
    t=torch.where(r<.2,torch.randint(0,200,(b,),generator=g),torch.where(r<.35,torch.randint(200,650,(b,),generator=g),torch.randint(650,1000,(b,),generator=g)))
    eps=torch.randn(images.shape,generator=g)
    if shift:
        # Both views have the same object and same underlying noise in corresponding pixels.
        # Roll only noise, not rendered images. Valid region excludes wrapped columns.
        t[1]=t[0]
        if step%2==0:t[:]=torch.randint(650,1000,(1,),generator=g)
        eps[1]=torch.roll(eps[0],shifts=shift,dims=-1)
    a=bar[t,None,None,None];x=a.sqrt()*images+(1-a).sqrt()*eps
    drop=torch.rand(b,generator=g)<.10;labels=labels.clone();labels[drop]=0
    pred=m(x,t,labels);obj=torch.tensor([k in ("object","sketch") for k in types],dtype=torch.bool)
    foreground=(images.max(1,keepdim=True).values>-.33).float()
    sketch_mask=torch.tensor([k=="sketch" for k in types])[:,None,None,None]
    foreground=torch.where(sketch_mask,(images.mean(1,keepdim=True)<.4).float(),foreground)
    # Shape/object foreground contribution is normalized by its actual area, preventing tiny details vanishing.
    normal=(pred-images).square().mean((1,2,3));gerr=grouped_error(pred,images,foreground)
    is_scene=torch.tensor([k=="scene" for k in types]);is_shape=torch.tensor([k=="shape" for k in types])
    is_sketch=classes<=-2
    pix=torch.where(is_scene,normal,torch.where(is_shape,.5*normal+.5*gerr,gerr)).mean()
    extra=pix.new_zeros(());anchor_loss=pix.new_zeros(());critic_loss=pix.new_zeros(())
    if bool(is_sketch.any()):
        pp=pred[is_sketch];tt=images[is_sketch]
        ink_target=(1-tt.mean(1,keepdim=True))/2;ink_pred=(1-pp.mean(1,keepdim=True).clamp(-1,1))/2
        # Avoid excessive stroke-normalized emphasis: optimize full image, coarse contours and ink density.
        pix=((pp-tt).abs()*(1+1.5*ink_target)).mean()
        extra=.30*F.l1_loss(F.avg_pool2d(pp,4),F.avg_pool2d(tt,4))+.20*F.l1_loss(F.avg_pool2d(pp,8),F.avg_pool2d(tt,8))+.65*F.l1_loss(ink_pred.mean((1,2,3)),ink_target.mean((1,2,3)))
        keep=is_sketch & (~drop)
        if bool(keep.any()):
            ink=(1-pred[keep].mean(1,keepdim=True).clamp(-1,1))/2
            logits=critic(F.interpolate(ink,size=(32,32),mode="bilinear",align_corners=False))
            critic_loss=F.cross_entropy(logits,-2-classes[keep])
    else:
        # Keep best V8's behavior as an explicit own-model anchor on replay data, not a foreign teacher.
        with torch.no_grad():prior=anchor(x,t,labels)
        anchor_loss=F.mse_loss(pred,prior)
    dx_t=images[:,:,:,1:]-images[:,:,:,:-1];dy_t=images[:,:,1:,:]-images[:,:,:-1,:]
    dx=(pred[:,:,:,1:]-pred[:,:,:,:-1]-dx_t).abs();dy=(pred[:,:,1:,:]-pred[:,:,:-1,:]-dy_t).abs()
    # Upweight supervised boundaries and internal edges, especially small distinct roof/trunk/snow/rays.
    edge=(dx*(1+5*dx_t.abs())).mean()+(dy*(1+5*dy_t.abs())).mean()
    rank=pix.new_zeros(())
    ids=obj & (~drop) & (t>=450) & (wrong!=labels).any(1)
    if step%2==0 and bool(ids.any()):
        neg=m(x[ids],t[ids],wrong[ids]);wrong_err=grouped_error(neg,images[ids],foreground[ids])
        # bounded margin on correctly conditioned reconstruction, not arbitrary divergence.
        rank=F.relu(.10+gerr[ids]-wrong_err).mean() if not bool(is_sketch.any()) else F.relu(.04+normal[ids]-(neg-images[ids]).square().mean((1,2,3))).mean()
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
    if bool(is_sketch.any()):
        aux=aux+.05*F.cross_entropy(heads[3](text_vec(m,full_labels[is_sketch])),-2-classes[is_sketch])
    equiv=pix.new_zeros(())
    if shift and not bool(drop.any()):
        # Align the predictions, explicitly discount wrapped borders, weight object contour.
        p0=torch.roll(pred[0],shifts=shift,dims=-1);mask=torch.ones((1,64,64))
        if shift>0:mask[:,:,:shift]=0
        else:mask[:,:,shift:]=0
        true0=torch.roll(images[0],shifts=shift,dims=-1)
        # Exact paired target alignment in overlap; ignore any pixels with clipping artifacts.
        same=(true0-images[1]).abs().max(0,keepdim=True).values<.02
        w=mask*same*(1+3*foreground[1]);equiv=((p0-pred[1]).abs().mean(0,keepdim=True)*w).sum()/w.sum().clamp_min(1)
    return pix+(.08 if bool(is_sketch.any()) else .45)*edge+.20*rank+aux+.35*equiv+extra+.035*critic_loss+.25*anchor_loss,rank.detach(),aux.detach(),equiv.detach(),critic_loss.detach(),anchor_loss.detach()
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
    shapes=[];objects=[];template_rows=[]
    for seed in (701,702):
        for i,(prompt,label) in enumerate(PROMPTS):
            before=to_png(sample(old,tokenize(prompt)[None],seed=seed)[0]);after=to_png(sample(m,tokenize(prompt)[None],seed=seed)[0])
            p1=f"v10-shape-{seed}-{i+1:02d}.png";p2=f"v11-shape-{seed}-{i+1:02d}.png";before.save(out/p1);after.save(out/p2)
            v3file=f"v3-shape-{seed}-{i+1:02d}.png";v3=Image.open(prior/v3file).convert("RGB");v3.save(out/v3file)
            shapes.append(dict(prompt=prompt,label=label,heldout=i>=4,seed=seed,v3=v3file,v3_diagnostic=diagnostic(v3,prompt),before=p1,after=p2,before_diagnostic=diagnostic(before.resize((32,32),Image.Resampling.NEAREST),prompt),after_diagnostic=diagnostic(after.resize((32,32),Image.Resampling.NEAREST),prompt)))
        for i,(prompt,label,kind) in enumerate(PROBES):
            before=to_png(sample(old,tokenize(prompt)[None],seed=seed)[0]);after=to_png(sample(m,tokenize(prompt)[None],seed=seed)[0])
            p1=f"v10-object-{seed}-{i+1:02d}.png";p2=f"v11-object-{seed}-{i+1:02d}.png";before.save(out/p1);after.save(out/p2)
            objects.append(dict(prompt=prompt,label=label,kind=kind,heldout="*" in label,seed=seed,before=p1,after=p2))
        # Objective template proxy on all 15 class-position combinations, both seeds.
        for k in KINDS:
            for pos in POS:
                prompt=k+" "+pos;ix=len(template_rows);before=to_png(sample(old,tokenize(prompt)[None],seed=seed)[0]);after=to_png(sample(m,tokenize(prompt)[None],seed=seed)[0])
                f1=f"template-v10-{ix:02d}.png";f2=f"template-v11-{ix:02d}.png";before.save(out/f1);after.save(out/f2)
                template_rows.append(dict(prompt=prompt,seed=seed,heldout=(k,pos) in HOLD,before=f1,after=f2,before_diagnostic=diagnostic_object(before,(k,pos)),after_diagnostic=diagnostic_object(after,(k,pos))))
    def grid(rows,n,name,header,three=False):
        pitch=590 if three else 410;g=Image.new("RGB",(1040,((n+3)//4)*pitch+50),(20,24,28));d=ImageDraw.Draw(g);font=ImageFont.truetype("DejaVuSans.ttf",14);title=ImageFont.truetype("DejaVuSans-Bold.ttf",20);d.text((12,8),header,font=title,fill=(235,240,240))
        for i,r in enumerate(rows[:n]):
            x=i%4*260;y=i//4*pitch+42;d.text((x+9,y),r["label"],font=font,fill=(151,230,202))
            for j,k in enumerate(("v3","before","after") if three else ("before","after")):d.text((x+5,y+30+j*185),("V3","V10","V11")[j] if three else ("V10","V11")[j],font=font,fill=(220,220,220));g.paste(Image.open(out/r[k]).resize((176,176),Image.Resampling.NEAREST),(x+66,y+23+j*185))
        g.save(out/name)
    grid(shapes,8,"uria-v11-shapes.png","URIA V3 32px vs V10/V11 64px / SHAPE RETENTION / SEED701",True)
    grid(objects,len(PROBES),"uria-v11-objects.png","URIA V10 vs V11 / RAW 64px OBJECTS / SEED701 / * HELD-OUT")
    return shapes,objects,template_rows
def object_summary(rows):
    out={}
    for ver in ("before","after"):
        out[ver]={}
        for label,group in (("all",rows),("heldout",[r for r in rows if r["heldout"]])):
            a=[r[ver+"_diagnostic"] for r in group];out[ver][label]={"n":len(a),"kind_ok":sum(x["kind_ok"] for x in a),"position_ok":sum(x["position_ok"] for x in a),"both":sum(x["kind_ok"] and x["position_ok"] for x in a),"mean_expected_mae":sum(x["expected_rgb_mae"] for x in a)/len(a)}
    return out
def judge_data(groups,split):
    xs=[];ys=[];names=list(SKETCH_CLASSES)
    for j,name in enumerate(names):
        for key,strokes in groups[name][split]:
            im=np.asarray(raster(strokes).convert("L"),dtype=np.float32)
            xs.append(1-im/255);ys.append(j)
    x=torch.from_numpy(np.stack(xs))[:,None];x=F.interpolate(x,size=(32,32),mode="bilinear",align_corners=False)
    return x,torch.tensor(ys)
def train_judge(groups):
    torch.manual_seed(1009292);names=list(SKETCH_CLASSES)
    net=torch.nn.Sequential(torch.nn.Conv2d(1,16,5,padding=2),torch.nn.ReLU(),torch.nn.MaxPool2d(2),torch.nn.Conv2d(16,32,3,padding=1),torch.nn.ReLU(),torch.nn.MaxPool2d(2),torch.nn.Conv2d(32,48,3,padding=1),torch.nn.ReLU(),torch.nn.MaxPool2d(2),torch.nn.Flatten(),torch.nn.Linear(48*4*4,len(names)))
    x,y=judge_data(groups,"judge_train");v,vy=judge_data(groups,"judge_test");opt=torch.optim.AdamW(net.parameters(),lr=.002)
    for epoch in range(7):
        net.train()
        for ids in torch.randperm(len(x)).split(64):
            opt.zero_grad(set_to_none=True);l=F.cross_entropy(net(x[ids]),y[ids]);l.backward();opt.step()
    net.eval()
    with torch.no_grad():acc=float((net(v).argmax(1)==vy).float().mean())
    print("V10_JUDGE",len(x),len(v),acc,flush=True)
    return net,dict(train_count=len(x),test_count=len(v),heldout_accuracy=acc,parameters=sum(p.numel() for p in net.parameters()),method="independent scratch CNN trained on human-drawing IDs never used by Uria; generated-domain scores are diagnostic only")
def judge_img(net,im,expected):
    a=np.asarray(im.convert("RGB"),dtype=np.float32)/255;gray=a.mean(2);ink=float((gray<.6).mean());white=float((gray>.8).mean());chroma=float((a.max(2)-a.min(2)).mean())
    x=torch.from_numpy(1-gray)[None,None];x=F.interpolate(x,size=(32,32),mode="bilinear",align_corners=False)
    with torch.no_grad():p=net(x).softmax(1)[0];j=int(p.argmax())
    name=list(SKETCH_CLASSES)[j];style=white>.50 and .015<=ink<=.50 and chroma<.16
    return dict(predicted=name,expected=expected,confidence=float(p[j]),white_fraction=white,ink_fraction=ink,chroma=chroma,style_ok=style,correct=style and name==expected)
def sketch_previews(m,old,groups,out):
    judge,info=train_judge(groups);rows=[];cases=[]
    for name in SKETCH_CLASSES:cases.append((name,sketch_caption(name,7)))
    variants={"house":"карандашный набросок домика","tree":"нарисуй дерево на белом листе","mountain":"контурный рисунок горы","sun":"эскиз солнышка","flower":"цветок карандашом на бумаге","car":"чёрно-белый эскиз автомобиля"}
    cases.extend(variants.items())
    # One real heldout human reference per class, neither generator nor judge training example.
    refs={}
    for name in SKETCH_CLASSES:
        key,strokes=groups[name]["judge_test"][0];f="human-reference-"+name+".png";raster(strokes).save(out/f);refs[name]={"filename":f,"source_id":key}
    for seed in (701,702):
        for i,(name,prompt) in enumerate(cases):
            before=to_png(sample(old,tokenize(prompt)[None],seed=seed)[0]);after=to_png(sample(m,tokenize(prompt)[None],seed=seed)[0])
            p1=f"v10-sketch-{seed}-{i+1:02d}.png";p2=f"v11-sketch-{seed}-{i+1:02d}.png";before.save(out/p1);after.save(out/p2)
            rows.append(dict(prompt=prompt,label=name,paraphrase=i>=6,seed=seed,before=p1,after=p2,before_diagnostic=judge_img(judge,before,name),after_diagnostic=judge_img(judge,after,name),human_reference=refs[name]))
    # Real target references shown only as labeled references, never as generated samples.
    g=Image.new("RGB",(1560,1350),(20,24,28));d=ImageDraw.Draw(g);font=ImageFont.truetype("DejaVuSans.ttf",17);title=ImageFont.truetype("DejaVuSans-Bold.ttf",24)
    d.text((12,8),"URIA V10 vs V11 / RAW 64px / HUMAN DRAWING REFERENCES (CC BY 4.0)",font=title,fill=(235,240,240))
    for i,r in enumerate(rows[:12]):
        x=i%4*390;y=i//4*425+45
        d.text((x+10,y),r["prompt"][:34],font=font,fill=(151,230,202))
        for j,(fn,cap) in enumerate(((r["human_reference"]["filename"],"Human reference"),(r["before"],"V10"),(r["after"],"V11"))):
            yy=y+26+j*129;d.text((x+8,yy+7),cap,font=font,fill=(220,220,220));g.paste(Image.open(out/fn).resize((120,120),Image.Resampling.NEAREST),(x+236,yy))
    d.text((14,1320),"Human references: Google Quick, Draw! CC BY 4.0 / rasterized. V10/V11 are generated from noise.",font=font,fill=(200,220,215));g.save(out/"uria-v11-sketches.png")
    summary={}
    for k in ("before","after"):
        summary[k]={"count":len(rows),"style_ok":sum(x[k+"_diagnostic"]["style_ok"] for x in rows),"style_and_class":sum(x[k+"_diagnostic"]["correct"] for x in rows),"paraphrase_both":sum(x[k+"_diagnostic"]["correct"] for x in rows if x["paraphrase"])}
    return rows,summary,info
def main():
    p=argparse.ArgumentParser();p.add_argument("--v10",required=True);p.add_argument("--v8",required=True);p.add_argument("--out",required=True);p.add_argument("--quickdraw",required=True);p.add_argument("--prior-images");p.add_argument("--steps",type=int,default=2200);p.add_argument("--threads",type=int,default=2);p.add_argument("--smoke",action="store_true");a=p.parse_args()
    assert 1<=a.steps<=2200 and 1<=a.threads<=4
    torch.set_num_threads(a.threads);torch.manual_seed(SEED);torch.use_deterministic_algorithms(True,warn_only=True)
    groups=records(a.quickdraw);simple=simple_records(groups);seen=set();m=load(a.v10);anchor=anchor_load(a.v8);critic,critic_info=train_critic(simple,a.smoke);start_hash=tensor_hash(m);start=time.monotonic();bar=schedule(CFG);g=torch.Generator().manual_seed(SEED)
    heads=torch.nn.ModuleList([torch.nn.Linear(96,8),torch.nn.Linear(96,3),torch.nn.Linear(96,4),torch.nn.Linear(192,6)]);opt=torch.optim.AdamW(list(m.parameters())+list(heads.parameters()),lr=7e-5,foreach=False);logs=[];ranks=[];auxs=[];equivs=[];critics=[];anchors=[];n=6 if a.smoke else a.steps;counts=dict(shape=0,object=0,scene=0,sketch=0)
    for s in range(n):
        m.train();x,t,w,kinds,cl,po,co,sc,sp,shift=batch(s,simple,seen);opt.zero_grad(set_to_none=True);l,r,aux,equiv,cr,an=loss(m,heads,anchor,critic,x,t,w,kinds,cl,po,co,sc,sp,shift,bar,g,s);l.backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters())+list(heads.parameters()),1,error_if_nonfinite=True);opt.step();logs.append(float(l.detach()));ranks.append(float(r));auxs.append(float(aux));equivs.append(float(equiv));critics.append(float(cr));anchors.append(float(an))
        for k in kinds:counts[k]+=1
        if (s+1)%100==0 or s+1==n:print("URIA_V11",s+1,n,"loss",sum(logs[-100:])/len(logs[-100:]),"rank",sum(ranks[-100:])/len(ranks[-100:]),"sec",time.monotonic()-start,flush=True)
    train_seconds=time.monotonic()-start;assert tensor_hash(m)!=start_hash
    if a.smoke:
        z=sample(m,tokenize("цветущее дерево сакуры справа")[None],steps=4);assert torch.isfinite(z).all() and z.shape==(1,3,64,64)
        print("V11_SMOKE",PARAMS,"native",list(z.shape),"counts",counts,"rank",sum(ranks),"aux",sum(auxs),"equiv",sum(equivs),"critic",sum(critics),"anchor",sum(anchors),flush=True);return
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False);del opt;old=load(a.v10)
    path=out/"uria-21m-v11-coarse-fp16.pt";final_hash=tensor_hash(m)
    torch.save(dict(format="uria-pixel-ddpm-x0-v11-native64",model="Synthesis Uria V11 compact native64 coarse sketches",origin="continued_verified_own_V10",config=asdict(CFG),weights={k:v.detach().cpu().half() for k,v in m.state_dict().items()},tokenizer=TOKENIZER,training_steps=n,previous_checkpoint_sha256=V10_SHA,anchor_checkpoint_sha256=V8_SHA),path)
    m.load_state_dict(torch.load(path,weights_only=True,map_location="cpu")["weights"])
    shapes,objects,templates=previews(m,old,out,Path(a.prior_images));sketches,sketch_summary,judge_info=sketch_previews(m,old,groups,out);summary={}
    for k in ("v3","before","after"):summary[k]=summarize([dict(heldout=x["heldout"],diagnostic=x[k+"_diagnostic"]) for x in shapes])
    report=dict(model="Uria V11 native64 coarse human sketches candidate",parameters=PARAMS,config=asdict(CFG),tokenizer=TOKENIZER,parent_checkpoint_sha256=V10_SHA,anchor_checkpoint_sha256=V8_SHA,start_weights_sha=start_hash,trained_fp32_weights_sha=final_hash,saved_checkpoint_sha256=sha_file(path),reloaded_fp16_as_fp32_weights_sha=tensor_hash(m),checkpoint_bytes=path.stat().st_size,training_steps=n,batch=2,training_images_seen=n*2,counts=counts,training_seed=SEED,training_object_combos=len(TRAIN),heldout_object_combinations=sorted(HOLD),optimizer_state_saved=False,train_seconds=train_seconds,total_seconds=time.monotonic()-start,loss_first=logs[0],loss_last=logs[-1],rank_mean=sum(ranks)/len(ranks),aux_mean=sum(auxs)/len(auxs),equivariance_mean=sum(equivs)/len(equivs),training_only_auxiliary_heads=8*96+8+3*96+3+4*96+4+192*6+6,critic_info=critic_info,critic_loss_mean=sum(critics)/len(critics),anchor_loss_mean=sum(anchors)/len(anchors),simple_pool_counts={k:len(v) for k,v in simple.items()},new_vs_v10_source_ids=len(seen-set(key for group in groups.values() for key,_ in group["generator"][:320])),shape_diagnostics=summary,object_template_diagnostics=object_summary(templates),shape_samples=shapes,object_samples=objects,template_samples=templates,sketch_samples=sketches,sketch_diagnostics=sketch_summary,independent_judge=judge_info,quickdraw_unique_source_ids_seen=len(seen),quickdraw_split_counts={k:{s:len(v) for s,v in rows.items()} for k,rows in groups.items()},quickdraw_source="Google Quick, Draw! Dataset CC BY 4.0 https://github.com/googlecreativelab/quickdraw-dataset; modifications: selected recognized records, rasterization, scale/translation/width augmentation",quickdraw_hashes=json.loads((Path(a.quickdraw)/"source-hashes.json").read_text()),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,limitations="Template RGB similarity is a rough transparent proxy using synthetic references; cannot establish real object understanding. Inspect raw images. No automatic promotion.")
    (out/"report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print("URIA_V11_FINAL",json.dumps({k:v for k,v in report.items() if not k.endswith("samples")},ensure_ascii=False),flush=True)
if __name__=="__main__":main()
