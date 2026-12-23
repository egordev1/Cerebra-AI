"""V13: real MIT Fashion-MNIST article images, best V8 parent and V12 shape teacher."""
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
from fashion_data import CLASSES as PHOTO_CLASSES,splits as photo_splits,image as photo_image,caption as photo_caption,SHA as PHOTO_SHA
from conditional_v2 import sha_file,diagnostic,summarize
from curriculum_v5 import choose,PROBES
from train import tensor_hash,to_png,PROMPTS
V8_SHA="01906019d9fd31cccce89d496926383379ad5e9b3474f582d35c255992ebfab4"
V12_SHA="896939d042296f84edee7cf9d6a6415ca8ebdb6c1075a53dccc52a474541a3cd"
SEED=1312611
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
def fashion_batch(step,data,seen):
    x,_,_,_,groups=data;keys=list(PHOTO_CLASSES);xs=[];labels=[];wrong=[];cls=[]
    paired=step%4==0
    for j in range(2):
        idx=step*2+(0 if paired else j);k=keys[idx%len(keys)];rid=groups[k]["generator"][(idx//len(keys))%len(groups[k]["generator"])];seed=(SEED<<24)+idx+800000000;seen.add(rid)
        im=photo_image(x[rid],seed);xs.append(torch.from_numpy(np.asarray(im,dtype=np.float32).copy()).permute(2,0,1)/127.5-1)
        labels.append(tokenize(photo_caption(k,seed+j,canonical=j==0)))
        wrong.append(tokenize(photo_caption(keys[(keys.index(k)+1)%len(keys)],seed+j,canonical=j==0)))
        cls.append(-2-keys.index(k))
    return torch.stack(xs),torch.stack(labels),torch.stack(wrong),["photo"]*2,torch.tensor(cls),torch.full((2,),-1),torch.full((2,),-1),torch.stack(labels),torch.stack(labels),0,paired
def batch(step,data,seen):
    cycle,slot=divmod(step,10)
    if slot in (1,3,5,7,9):return fashion_batch(cycle*5+(1,3,5,7,9).index(slot),data,seen)
    # 3 shape and 2 single-object paired replay steps per cycle.
    mapped={0:0,2:4,4:8,6:1,8:2}[slot]
    return replay_batch(cycle*10+mapped)
def grouped_error(pred,target,mask):
    e=(pred-target).square().mean(1,keepdim=True)
    fg=(e*mask).sum((1,2,3))/mask.sum((1,2,3)).clamp_min(1)
    bg=(e*(1-mask)).sum((1,2,3))/(1-mask).sum((1,2,3)).clamp_min(1)
    return fg+.45*bg
def text_vec(m,tokens):
    mask=tokens.ne(0).unsqueeze(-1)
    return m.text((m.embed(tokens)*mask).sum(1)/mask.sum(1).clamp(min=1))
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
    a=bar[t,None,None,None];x=a.sqrt()*images+(1-a).sqrt()*eps
    drop=torch.rand(b,generator=g)<.10;labels=labels.clone();labels[drop]=0
    pred=m(x,t,labels);obj=torch.tensor([k in ("object","photo") for k in types],dtype=torch.bool)
    foreground=(images.max(1,keepdim=True).values>-.33).float()
    # Shape/object foreground contribution is normalized by its actual area, preventing tiny details vanishing.
    normal=(pred-images).square().mean((1,2,3));gerr=grouped_error(pred,images,foreground)
    is_scene=torch.tensor([k=="scene" for k in types]);is_shape=torch.tensor([k=="shape" for k in types])
    pix=torch.where(is_scene,normal,torch.where(is_shape,.5*normal+.5*gerr,gerr)).mean()
    is_photo=classes<=-2;extra=pix.new_zeros(())
    if bool(is_photo.any()):
        pp=pred[is_photo];tt=images[is_photo];fg=(tt.mean(1,keepdim=True)>-.5).float()
        pix=((pp-tt).abs()*(1+1.5*fg)).mean()
        extra=.25*F.l1_loss(F.avg_pool2d(pp,4),F.avg_pool2d(tt,4))+.20*F.l1_loss(F.avg_pool2d(pp,8),F.avg_pool2d(tt,8))+.12*(pp-pp.mean(1,keepdim=True)).abs().mean()
    dx_t=images[:,:,:,1:]-images[:,:,:,:-1];dy_t=images[:,:,1:,:]-images[:,:,:-1,:]
    dx=(pred[:,:,:,1:]-pred[:,:,:,:-1]-dx_t).abs();dy=(pred[:,:,1:,:]-pred[:,:,:-1,:]-dy_t).abs()
    # Upweight supervised boundaries and internal edges, especially small distinct roof/trunk/snow/rays.
    edge=(dx*(1+5*dx_t.abs())).mean()+(dy*(1+5*dy_t.abs())).mean()
    rank=pix.new_zeros(())
    ids=obj & (~drop) & (t>=450) & (wrong!=labels).any(1)
    if step%2==0 and bool(ids.any()):
        neg=m(x[ids],t[ids],wrong[ids]);wrong_err=grouped_error(neg,images[ids],foreground[ids])
        # bounded margin on correctly conditioned reconstruction, not arbitrary divergence.
        rank=F.relu(.12+gerr[ids]-wrong_err).mean()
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
    if bool(is_photo.any()):
        aux=aux+.05*F.cross_entropy(heads[3](text_vec(m,full_labels[is_photo])),-2-classes[is_photo])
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
    elif types[0]=="object" and step%4==0:
        with torch.no_grad():target=anchor(x[:1],t[:1],labels[:1])
        teacher_loss=.10*F.mse_loss(pred[:1],target)
    elif types[0]=="scene":
        with torch.no_grad():target=anchor(x,t,labels)
        teacher_loss=.20*F.mse_loss(pred,target)
    return pix+(.15 if bool(is_photo.any()) else .45)*edge+.20*rank+aux+.45*equiv+teacher_loss+extra,rank.detach(),aux.detach(),equiv.detach(),teacher_loss.detach()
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
            p1=f"v8-shape-{seed}-{i+1:02d}.png";p2=f"v13-shape-{seed}-{i+1:02d}.png";before=Image.open(prior/p1).convert("RGB");after=to_png(sample(m,tokenize(prompt)[None],seed=seed)[0]);before.save(out/p1);after.save(out/p2)
            v3file=f"v3-shape-{seed}-{i+1:02d}.png";v3=Image.open(prior/v3file).convert("RGB");v3.save(out/v3file)
            shapes.append(dict(prompt=prompt,label=label,heldout=i>=4,seed=seed,v3=v3file,v3_diagnostic=diagnostic(v3,prompt),before=p1,after=p2,before_diagnostic=diagnostic(before.resize((32,32),Image.Resampling.NEAREST),prompt),after_diagnostic=diagnostic(after.resize((32,32),Image.Resampling.NEAREST),prompt)))
        for i,(prompt,label,kind) in enumerate(PROBES):
            p1=f"v8-object-{seed}-{i+1:02d}.png";p2=f"v13-object-{seed}-{i+1:02d}.png";before=Image.open(prior/p1).convert("RGB");after=to_png(sample(m,tokenize(prompt)[None],seed=seed)[0]);before.save(out/p1);after.save(out/p2)
            objects.append(dict(prompt=prompt,label=label,kind=kind,heldout="*" in label,seed=seed,before=p1,after=p2))
        # Objective template proxy on all 15 class-position combinations, both seeds.
        for k in KINDS:
            for pos in POS:
                prompt=k+" "+pos;ix=len(template_rows);f1=f"template-v8-{ix:02d}.png";f2=f"template-v13-{ix:02d}.png";before=Image.open(prior/f1).convert("RGB");after=to_png(sample(m,tokenize(prompt)[None],seed=seed)[0]);before.save(out/f1);after.save(out/f2)
                template_rows.append(dict(prompt=prompt,seed=seed,heldout=(k,pos) in HOLD,before=f1,after=f2,before_diagnostic=diagnostic_object(before,(k,pos)),after_diagnostic=diagnostic_object(after,(k,pos))))
    def grid(rows,n,name,header,three=False):
        pitch=590 if three else 410;g=Image.new("RGB",(1040,((n+3)//4)*pitch+50),(20,24,28));d=ImageDraw.Draw(g);font=ImageFont.truetype("DejaVuSans.ttf",14);title=ImageFont.truetype("DejaVuSans-Bold.ttf",20);d.text((12,8),header,font=title,fill=(235,240,240))
        for i,r in enumerate(rows[:n]):
            x=i%4*260;y=i//4*pitch+42;d.text((x+9,y),r["label"],font=font,fill=(151,230,202))
            for j,k in enumerate(("v3","before","after") if three else ("before","after")):d.text((x+5,y+30+j*185),("V3","V8","V13")[j] if three else ("V8","V13")[j],font=font,fill=(220,220,220));g.paste(Image.open(out/r[k]).resize((176,176),Image.Resampling.NEAREST),(x+66,y+23+j*185))
        g.save(out/name)
    grid(shapes,8,"uria-v13-shapes.png","URIA V3 32px vs V8/V13 64px / SHAPE RETENTION / SEED701",True)
    grid(objects,len(PROBES),"uria-v13-objects.png","URIA V8 vs V13 / RAW 64px OBJECTS / SEED701 / * HELD-OUT")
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
        p1=f"v8-stress-{i+1:02d}.png";p2=f"v13-stress-{i+1:02d}.png";before=Image.open(prior/p1).convert("RGB");after=to_png(sample(m,tokenize(prompt)[None],seed=703)[0]);before.save(out/p1);after.save(out/p2)
        stress.append(dict(prompt=prompt,label=prompt,kind=k,position=pos,seed=703,heldout=(k,pos) in HOLD,before=p1,after=p2,before_diagnostic=diagnostic_object(before,(k,pos)) if k in KINDS else None,after_diagnostic=diagnostic_object(after,(k,pos)) if k in KINDS else None))
    # Wider text-friendly stress panel, actual same seed results only.
    g=Image.new("RGB",(1560,1350),(20,24,28));d=ImageDraw.Draw(g);font=ImageFont.truetype("DejaVuSans.ttf",16);title=ImageFont.truetype("DejaVuSans-Bold.ttf",24);d.text((12,8),"URIA V8 vs V13 / RAW 64px / NEW PHRASES & UNKNOWN CONCEPTS / SEED703",font=title,fill=(235,240,240))
    for i,r in enumerate(stress):
        x=i%4*390;y=i//4*425+42
        line="";lines=[]
        for w in r["prompt"].split():
            trial=(line+" "+w).strip()
            if d.textlength(trial,font=font)>370 and line:lines.append(line);line=w
            else:line=trial
        if line:lines.append(line)
        for j,ln in enumerate(lines[:2]):d.text((x+10,y+j*20),ln,font=font,fill=(151,230,202))
        for j,k in enumerate(("before","after")):d.text((x+10,y+50+j*180),("V8","V13")[j],font=font,fill=(220,220,220));g.paste(Image.open(out/r[k]).resize((160,160),Image.Resampling.NEAREST),(x+206,y+44+j*180))
    g.save(out/"uria-v13-stress.png")
    return shapes,objects,template_rows,stress
def object_summary(rows):
    out={}
    for ver in ("before","after"):
        out[ver]={}
        for label,group in (("all",rows),("heldout",[r for r in rows if r["heldout"]])):
            a=[r[ver+"_diagnostic"] for r in group];out[ver][label]={"n":len(a),"kind_ok":sum(x["kind_ok"] for x in a),"position_ok":sum(x["position_ok"] for x in a),"both":sum(x["kind_ok"] and x["position_ok"] for x in a),"mean_expected_mae":sum(x["expected_rgb_mae"] for x in a)/len(a)}
    return out
def train_photo_judge(data):
    torch.manual_seed(1312701);x,y,xt,yt,groups=data;keys=list(PHOTO_CLASSES)
    def get(split,arr):
        xs=[];ys=[]
        for j,k in enumerate(keys):
            for rid in groups[k][split]:
                im=np.asarray(photo_image(arr[rid]).convert("L"),dtype=np.float32)/255
                xs.append(im);ys.append(j)
        xx=torch.from_numpy(np.stack(xs))[:,None];return F.interpolate(xx,size=(32,32),mode="bilinear",align_corners=False),torch.tensor(ys)
    xx,yy=get("judge_train",x);vv,vy=get("judge_test",xt)
    net=torch.nn.Sequential(torch.nn.Conv2d(1,16,5,padding=2),torch.nn.ReLU(),torch.nn.MaxPool2d(2),torch.nn.Conv2d(16,32,3,padding=1),torch.nn.ReLU(),torch.nn.MaxPool2d(2),torch.nn.Conv2d(32,48,3,padding=1),torch.nn.ReLU(),torch.nn.MaxPool2d(2),torch.nn.Flatten(),torch.nn.Linear(48*4*4,len(keys)))
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    for epoch in range(6):
        net.train()
        for ids in torch.randperm(len(xx)).split(96):
            opt.zero_grad(set_to_none=True);l=F.cross_entropy(net(xx[ids]),yy[ids]);l.backward();opt.step()
    net.eval()
    with torch.no_grad():acc=float((net(vv).argmax(1)==vy).float().mean())
    print("V13_INDEPENDENT_PHOTO_JUDGE",len(xx),len(vv),acc,flush=True)
    return net,dict(train_count=len(xx),test_count=len(vv),heldout_accuracy=acc,parameters=sum(p.numel() for p in net.parameters()),method="scratch CNN trained only on disjoint source photo IDs, evaluated official heldout test subset; generated-domain proxy only")
def judge_photo(net,im,k):
    a=np.asarray(im,dtype=np.float32)/255;gray=a.mean(2);chroma=float((a.max(2)-a.min(2)).mean());fg=float((gray>.18).mean());border=np.concatenate([gray[:5].ravel(),gray[-5:].ravel(),gray[:,:5].ravel(),gray[:,-5:].ravel()]);bg=float(border.mean())
    x=torch.from_numpy(gray)[None,None];x=F.interpolate(x,size=(32,32),mode="bilinear",align_corners=False)
    with torch.no_grad():p=net(x).softmax(1)[0];j=list(PHOTO_CLASSES)[int(p.argmax())]
    style=chroma<.10 and .06<=fg<=.75 and bg<.22
    return dict(predicted=PHOTO_CLASSES[j],expected=PHOTO_CLASSES[k],confidence=float(p.max()),foreground_fraction=fg,border_brightness=bg,chroma=chroma,style_ok=style,correct=style and j==k)
def photo_previews(m,old,data,out):
    judge,info=train_photo_judge(data);_,_,xt,_,groups=data;rows=[];cases=[]
    for k in PHOTO_CLASSES:cases.append((k,photo_caption(k,7,canonical=True)))
    cases.extend([(0,"серый снимок футболочки на тёмном фоне"),(1,"покажи пару длинных штанов в оттенках серого"),(3,"монохромное изображение платья"),(7,"предметная фотография спортивной обуви"),(8,"чёрно-белый снимок дамской сумочки"),(9,"серое изображение зимнего ботинка")])
    refs={}
    for k in PHOTO_CLASSES:
        rid=groups[k]["judge_test"][0];f=f"human-photo-reference-{k}.png";photo_image(xt[rid]).save(out/f);refs[k]={"filename":f,"official_test_index":rid}
    for seed in (701,702):
        for i,(k,prompt) in enumerate(cases):
            before=to_png(sample(old,tokenize(prompt)[None],seed=seed)[0]);after=to_png(sample(m,tokenize(prompt)[None],seed=seed)[0])
            p1=f"v8-photo-{seed}-{i+1:02d}.png";p2=f"v13-photo-{seed}-{i+1:02d}.png";before.save(out/p1);after.save(out/p2)
            rows.append(dict(prompt=prompt,label=PHOTO_CLASSES[k],paraphrase=i>=6,seed=seed,before=p1,after=p2,before_diagnostic=judge_photo(judge,before,k),after_diagnostic=judge_photo(judge,after,k),real_reference=refs[k]))
    g=Image.new("RGB",(1560,1350),(20,24,28));d=ImageDraw.Draw(g);font=ImageFont.truetype("DejaVuSans.ttf",16);title=ImageFont.truetype("DejaVuSans-Bold.ttf",24);d.text((12,8),"URIA V8 vs V13 / RAW 64px / REAL FASHION-MNIST REFERENCES (MIT)",font=title,fill=(235,240,240))
    for i,r in enumerate(rows[:12]):
        x=i%4*390;y=i//4*425+45;d.text((x+10,y),r["prompt"][:36],font=font,fill=(151,230,202))
        for j,(fn,cap) in enumerate(((r["real_reference"]["filename"],"Real source 28px"),(r["before"],"V8"),(r["after"],"V13"))):
            yy=y+26+j*129;d.text((x+8,yy+7),cap,font=font,fill=(220,220,220));g.paste(Image.open(out/fn).resize((120,120),Image.Resampling.NEAREST),(x+236,yy))
    d.text((14,1320),"Real source: Fashion-MNIST © 2017 Zalando SE, MIT; resized from 28px. V8/V13 generated from noise.",font=font,fill=(200,220,215));g.save(out/"uria-v13-photos.png")
    summary={}
    for k in ("before","after"):summary[k]={"count":len(rows),"style_ok":sum(x[k+"_diagnostic"]["style_ok"] for x in rows),"style_and_class":sum(x[k+"_diagnostic"]["correct"] for x in rows),"paraphrase_both":sum(x[k+"_diagnostic"]["correct"] for x in rows if x["paraphrase"])}
    return rows,summary,info
def main():
    p=argparse.ArgumentParser();p.add_argument("--v8",required=True);p.add_argument("--v12",required=True);p.add_argument("--fashion",required=True);p.add_argument("--out",required=True);p.add_argument("--prior-images");p.add_argument("--steps",type=int,default=2400);p.add_argument("--threads",type=int,default=2);p.add_argument("--smoke",action="store_true");a=p.parse_args()
    assert 1<=a.steps<=2400 and 1<=a.threads<=4
    torch.set_num_threads(a.threads);torch.manual_seed(SEED);torch.use_deterministic_algorithms(True,warn_only=True)
    data=photo_splits(a.fashion);seen=set();m=load(a.v8);anchor=load(a.v8);anchor.eval();anchor.requires_grad_(False);mentor=geometry_teacher(a.v12);start_hash=tensor_hash(m);start=time.monotonic();bar=schedule(CFG);g=torch.Generator().manual_seed(SEED)
    heads=torch.nn.ModuleList([torch.nn.Linear(96,8),torch.nn.Linear(96,3),torch.nn.Linear(96,4),torch.nn.Linear(192,6)]);opt=torch.optim.AdamW(list(m.parameters())+list(heads.parameters()),lr=6e-5,foreach=False);logs=[];ranks=[];auxs=[];equivs=[];teachers=[];n=4 if a.smoke else a.steps;counts=dict(shape=0,object=0,scene=0,photo=0)
    for s in range(n):
        m.train();x,t,w,kinds,cl,po,co,sc,sp,shift,paired=batch(s,data,seen);opt.zero_grad(set_to_none=True);l,r,aux,equiv,teacher=loss(m,heads,mentor,anchor,x,t,w,kinds,cl,po,co,sc,sp,shift,paired,bar,g,s);l.backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters())+list(heads.parameters()),1,error_if_nonfinite=True);opt.step();logs.append(float(l.detach()));ranks.append(float(r));auxs.append(float(aux));equivs.append(float(equiv));teachers.append(float(teacher))
        for k in kinds:counts[k]+=1
        if (s+1)%100==0 or s+1==n:print("URIA_V13",s+1,n,"loss",sum(logs[-100:])/len(logs[-100:]),"rank",sum(ranks[-100:])/len(ranks[-100:]),"sec",time.monotonic()-start,flush=True)
    train_seconds=time.monotonic()-start;assert tensor_hash(m)!=start_hash
    if a.smoke:
        z=sample(m,tokenize("цветущее дерево сакуры справа")[None],steps=4);assert torch.isfinite(z).all() and z.shape==(1,3,64,64)
        print("V13_SMOKE",PARAMS,"native",list(z.shape),"counts",counts,"rank",sum(ranks),"aux",sum(auxs),"equiv",sum(equivs),"teacher",sum(teachers),flush=True);return
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False);del opt;old=load(a.v8)
    path=out/"uria-21m-v13-fashion-fp16.pt";final_hash=tensor_hash(m)
    torch.save(dict(format="uria-pixel-ddpm-x0-v13-native64",model="Synthesis Uria V13 compact native64 fashion photos",origin="continued_verified_own_V8",config=asdict(CFG),weights={k:v.detach().cpu().half() for k,v in m.state_dict().items()},tokenizer=TOKENIZER,training_steps=n,previous_checkpoint_sha256=V8_SHA,geometry_teacher_sha256=V12_SHA),path)
    m.load_state_dict(torch.load(path,weights_only=True,map_location="cpu")["weights"])
    shapes,objects,templates,stress=previews(m,old,out,Path(a.prior_images));photos,photo_summary,judge_info=photo_previews(m,old,data,out);summary={}
    for k in ("v3","before","after"):summary[k]=summarize([dict(heldout=x["heldout"],diagnostic=x[k+"_diagnostic"]) for x in shapes])
    report=dict(model="Uria V13 native64 fashion-photo candidate",parameters=PARAMS,config=asdict(CFG),tokenizer=TOKENIZER,parent_checkpoint_sha256=V8_SHA,geometry_teacher_sha256=V12_SHA,start_weights_sha=start_hash,trained_fp32_weights_sha=final_hash,saved_checkpoint_sha256=sha_file(path),reloaded_fp16_as_fp32_weights_sha=tensor_hash(m),checkpoint_bytes=path.stat().st_size,training_steps=n,batch=2,training_images_seen=n*2,counts=counts,training_seed=SEED,training_object_combos=len(TRAIN),heldout_object_combinations=sorted(HOLD),optimizer_state_saved=False,train_seconds=train_seconds,total_seconds=time.monotonic()-start,loss_first=logs[0],loss_last=logs[-1],rank_mean=sum(ranks)/len(ranks),aux_mean=sum(auxs)/len(auxs),equivariance_mean=sum(equivs)/len(equivs),teacher_loss_mean=sum(teachers)/len(teachers),training_only_auxiliary_heads=8*96+8+3*96+3+4*96+4+192*6+6,photo_unique_source_ids_seen=len(seen),photo_source_hashes=PHOTO_SHA,v8_baseline_provenance="V12 verified same-seed raw archive (run 51217424883), new fashion prompts regenerated from exact V8",photo_source="Fashion-MNIST MIT Copyright 2017 Zalando SE, official source https://github.com/zalandoresearch/fashion-mnist; original 28px grayscale, resized/translated/flipped to native model 64px",photo_diagnostics=photo_summary,independent_photo_judge=judge_info,photo_samples=photos,shape_diagnostics=summary,object_template_diagnostics=object_summary(templates),shape_samples=shapes,object_samples=objects,template_samples=templates,stress_samples=stress,stress_known_proxy={k:{"count":sum(x[k+"_diagnostic"] is not None for x in stress),"both":sum(x[k+"_diagnostic"]["kind_ok"] and x[k+"_diagnostic"]["position_ok"] for x in stress if x[k+"_diagnostic"] is not None)} for k in ("before","after")},peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,limitations="Template RGB similarity is a rough transparent proxy using synthetic references; cannot establish real object understanding. Inspect raw images. No automatic promotion.")
    (out/"report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print("URIA_V13_FINAL",json.dumps({k:v for k,v in report.items() if not k.endswith("samples")},ensure_ascii=False),flush=True)
if __name__=="__main__":main()
