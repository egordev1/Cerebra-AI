"""V9: two-object compositional scenes and learned ordered word pairs, own V8 continuation."""
import argparse,json,time,random,resource
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import torch
from torch.nn import functional as F
from uria import Uria,schedule
from native64 import CFG as OLD_CFG,sample
from scene_v4 import TOKENIZER as OLD_TOKENIZER,tokenize as tokenize_v1,TRAIN as SCENE_TRAIN,scene,caption as scene_caption,shape_caption
from multi_v9 import TOKENIZER,VOCAB_SIZE,tokenize,TRAIN as MULTI_TRAIN,HOLD as MULTI_HOLD,draw as multi_draw,caption as multi_caption
from shapes import TRAIN as SHAPE_TRAIN,draw as shape_draw
from objects_v6 import TRAIN,HOLD,KINDS,POS,draw as object_draw,caption as object_caption
from conditional_v2 import sha_file,diagnostic,summarize
from curriculum_v5 import choose,PROBES
from train import tensor_hash,to_png,PROMPTS
V8_SHA="01906019d9fd31cccce89d496926383379ad5e9b3474f582d35c255992ebfab4"
CFG=replace(OLD_CFG,vocab=VOCAB_SIZE)
PARAMS=21261987
SEED=809227
def load(path):
    assert sha_file(path)==V8_SHA
    ck=torch.load(path,map_location="cpu",weights_only=True)
    assert ck["format"]=="uria-pixel-ddpm-x0-v8-native64" and ck["config"]==asdict(OLD_CFG) and ck["tokenizer"]==OLD_TOKENIZER
    m=Uria(OLD_CFG);m.load_state_dict(ck["weights"],strict=True)
    assert tensor_hash(m)=="44a0c97bf43f801edc5da0da69a1e7d23603ee7f022b61af1d695c66a23e35c1"
    assert sum(p.numel() for p in m.parameters())==21065379
    return m
def transfer(old):
    m=Uria(CFG);sd=old.state_dict();e=m.embed.weight.detach().clone();e[:1024].copy_(sd["embed.weight"]);e[1024:].zero_();sd["embed.weight"]=e;m.load_state_dict(sd,strict=True)
    # Learn new bigram embedding on old captions only, to preserve existing condition before multi-object transfer.
    phrases=[]
    for i,c in enumerate(SHAPE_TRAIN):phrases.extend(shape_caption(c,SEED+i*10+j) for j in range(4))
    for i,c in enumerate(TRAIN):phrases.extend(object_caption(c,SEED+1000+i*10+j) for j in range(4))
    v1=torch.stack([tokenize_v1(t) for t in phrases]);v2=torch.stack([tokenize(t) for t in phrases]);mask=v1.ne(0).unsqueeze(-1)
    target=(old.embed(v1)*mask).sum(1)/mask.sum(1).clamp(min=1);target=target.detach()
    opt=torch.optim.AdamW(m.embed.parameters(),lr=.005)
    for _ in range(100):
        mask=v2.ne(0).unsqueeze(-1);pred=(m.embed(v2)*mask).sum(1)/mask.sum(1).clamp(min=1)
        l=F.mse_loss(pred,target);opt.zero_grad(set_to_none=True);l.backward();opt.step()
    print("V9_TOKEN_TRANSFER",float(l.detach()),flush=True)
    assert sum(p.numel() for p in m.parameters())==PARAMS
    return m
def batch(step,b=2):
    assert b==2
    xs=[];labels=[];wrong=[];types=[];class_ids=[];pos_ids=[];color_ids=[];sameclass=[];samepos=[]
    cycle,slot=divmod(step,10);kind="shape" if slot in (0,4,8) else "scene" if slot==9 else "object" if slot in (1,5,7) else "multi"
    pair=None;shift=0
    if kind=="object":
        # Five object steps per ten: each class once, then cycle position pairs.
        oi=[1,5,7].index(slot);class_name=KINDS[(oi+cycle*3)%len(KINDS)]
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
        elif kind=="multi":
            combo=choose(MULTI_TRAIN,k,13000);style="outdoor" if k%4==0 else "dark";x=multi_draw(combo,seed,style);text=multi_caption(combo,seed,style)
            negative_pair=combo[::-1] if combo[::-1] in MULTI_TRAIN else sorted(c for c in MULTI_TRAIN if c!=combo and c[0]==combo[0])[k%len([c for c in MULTI_TRAIN if c!=combo and c[0]==combo[0]])]
            negative=multi_caption(negative_pair,seed,style)
            class_ids.append(-1);pos_ids.append(-1);color_ids.append(-1);sameclass.append(tokenize(text));samepos.append(tokenize(text))
        else:
            combo=choose(SCENE_TRAIN,k,12000);x=scene(combo,seed);text=scene_caption(combo,seed);negative=text
            class_ids.append(-1);pos_ids.append(-1);color_ids.append(-1);sameclass.append(tokenize(text));samepos.append(tokenize(text))
        xs.append(x);labels.append(tokenize(text));wrong.append(tokenize(negative));types.append(kind)
    return torch.stack(xs),torch.stack(labels),torch.stack(wrong),types,torch.tensor(class_ids),torch.tensor(pos_ids),torch.tensor(color_ids),torch.stack(sameclass),torch.stack(samepos),shift
def grouped_error(pred,target,mask):
    e=(pred-target).square().mean(1,keepdim=True)
    fg=(e*mask).sum((1,2,3))/mask.sum((1,2,3)).clamp_min(1)
    bg=(e*(1-mask)).sum((1,2,3))/(1-mask).sum((1,2,3)).clamp_min(1)
    return fg+.45*bg
def text_vec(m,tokens):
    mask=tokens.ne(0).unsqueeze(-1)
    return m.text((m.embed(tokens)*mask).sum(1)/mask.sum(1).clamp(min=1))
def loss(m,heads,images,labels,wrong,types,classes,positions,colors,sameclass,samepos,shift,bar,g,step):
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
    pred=m(x,t,labels);obj=torch.tensor([k in ("object","multi") for k in types],dtype=torch.bool)
    foreground=(images.max(1,keepdim=True).values>-.33).float()
    # Shape/object foreground contribution is normalized by its actual area, preventing tiny details vanishing.
    normal=(pred-images).square().mean((1,2,3));gerr=grouped_error(pred,images,foreground)
    is_scene=torch.tensor([k in ("scene","multi") for k in types]);is_shape=torch.tensor([k=="shape" for k in types])
    pix=torch.where(is_scene,normal,torch.where(is_shape,.5*normal+.5*gerr,gerr)).mean()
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
    return pix+.45*edge+.20*rank+aux+.35*equiv,rank.detach(),aux.detach(),equiv.detach()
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
            before=to_png(sample(old,tokenize_v1(prompt)[None],seed=seed)[0]);after=to_png(sample(m,tokenize(prompt)[None],seed=seed)[0])
            p1=f"v8-shape-{seed}-{i+1:02d}.png";p2=f"v9-shape-{seed}-{i+1:02d}.png";before.save(out/p1);after.save(out/p2)
            v3file=f"v3-shape-{seed}-{i+1:02d}.png";v3=Image.open(prior/v3file).convert("RGB");v3.save(out/v3file)
            shapes.append(dict(prompt=prompt,label=label,heldout=i>=4,seed=seed,v3=v3file,v3_diagnostic=diagnostic(v3,prompt),before=p1,after=p2,before_diagnostic=diagnostic(before.resize((32,32),Image.Resampling.NEAREST),prompt),after_diagnostic=diagnostic(after.resize((32,32),Image.Resampling.NEAREST),prompt)))
        for i,(prompt,label,kind) in enumerate(PROBES):
            before=to_png(sample(old,tokenize_v1(prompt)[None],seed=seed)[0]);after=to_png(sample(m,tokenize(prompt)[None],seed=seed)[0])
            p1=f"v8-object-{seed}-{i+1:02d}.png";p2=f"v9-object-{seed}-{i+1:02d}.png";before.save(out/p1);after.save(out/p2)
            objects.append(dict(prompt=prompt,label=label,kind=kind,heldout="*" in label,seed=seed,before=p1,after=p2))
        # Objective template proxy on all 15 class-position combinations, both seeds.
        for k in KINDS:
            for pos in POS:
                prompt=k+" "+pos;ix=len(template_rows);before=to_png(sample(old,tokenize_v1(prompt)[None],seed=seed)[0]);after=to_png(sample(m,tokenize(prompt)[None],seed=seed)[0])
                f1=f"template-v8-{ix:02d}.png";f2=f"template-v9-{ix:02d}.png";before.save(out/f1);after.save(out/f2)
                template_rows.append(dict(prompt=prompt,seed=seed,heldout=(k,pos) in HOLD,before=f1,after=f2,before_diagnostic=diagnostic_object(before,(k,pos)),after_diagnostic=diagnostic_object(after,(k,pos))))
    def grid(rows,n,name,header,three=False):
        pitch=590 if three else 410;g=Image.new("RGB",(1040,((n+3)//4)*pitch+50),(20,24,28));d=ImageDraw.Draw(g);font=ImageFont.truetype("DejaVuSans.ttf",14);title=ImageFont.truetype("DejaVuSans-Bold.ttf",20);d.text((12,8),header,font=title,fill=(235,240,240))
        for i,r in enumerate(rows[:n]):
            x=i%4*260;y=i//4*pitch+42;d.text((x+9,y),r["label"],font=font,fill=(151,230,202))
            for j,k in enumerate(("v3","before","after") if three else ("before","after")):d.text((x+5,y+30+j*185),("V3","V8","V9")[j] if three else ("V8","V9")[j],font=font,fill=(220,220,220));g.paste(Image.open(out/r[k]).resize((176,176),Image.Resampling.NEAREST),(x+66,y+23+j*185))
        g.save(out/name)
    grid(shapes,8,"uria-v9-shapes.png","URIA V3 32px vs V8/V9 64px / SHAPE RETENTION / SEED701",True)
    grid(objects,len(PROBES),"uria-v9-objects.png","URIA V8 vs V9 / RAW 64px OBJECTS / SEED701 / * HELD-OUT")
    multi_rows=[]
    cases=[
        ("дом слева и дерево справа","House L / tree R *",("дом","дерево"),"dark"),
        ("дерево слева и дом справа","Tree L / house R",("дерево","дом"),"dark"),
        ("сакура слева и дом справа","Sakura L / house R *",("сакура","дом"),"dark"),
        ("дом слева и сакура справа","House L / sakura R",("дом","сакура"),"dark"),
        ("гора слева и солнце справа","Mountain L / sun R *",("гора","солнце"),"dark"),
        ("солнце слева и гора справа","Sun L / mountain R",("солнце","гора"),"dark"),
        ("дерево слева и гора справа","Tree L / mountain R *",("дерево","гора"),"dark"),
        ("гора слева и дерево справа","Mountain L / tree R",("гора","дерево"),"dark"),
        ("солнце слева и сакура справа","Sun L / sakura R",("солнце","сакура"),"dark"),
        ("сакура слева и солнце справа","Sakura L / sun R",("сакура","солнце"),"dark"),
        ("маленький домик слева и зелёное дерево справа на траве","House + tree landscape *",("дом","дерево"),"outdoor"),
        ("солнце слева и гора справа на фоне неба","Sun + mountain landscape",("солнце","гора"),"outdoor"),
        ("справа розовая сакура, слева домик на природе","Paraphrase house + sakura",("дом","сакура"),"outdoor"),
        ("гора слева и розовая сакура справа на траве","Mountain + sakura",("гора","сакура"),"outdoor")]
    def proxy(im,pair):
        a=np.asarray(im,dtype=np.float32)/255;result={}
        for i,k in enumerate(pair):
            sl=slice(0,32) if i==0 else slice(32,64);half=a[:,sl,:];area=int((half.max(2)>.28).sum())
            ds={}
            for cls in KINDS:
                ref=(object_draw((cls,("слева","справа")[i]),98765431).permute(1,2,0).numpy()+1)/2;ds[cls]=float(np.abs(half-ref[:,sl,:]).mean())
            pred=min(ds,key=ds.get);result[("left","right")[i]]=dict(pixels=area,predicted=pred,expected=k,ok=area>=35 and pred==k and ds[k]<.15,expected_mae=ds[k])
        result["both"]=all(result[p]["ok"] for p in ("left","right"));return result
    for seed in (701,702):
        for i,(prompt,label,pair,style) in enumerate(cases):
            before=to_png(sample(old,tokenize_v1(prompt)[None],seed=seed)[0]);after=to_png(sample(m,tokenize(prompt)[None],seed=seed)[0])
            p1=f"v8-multi-{seed}-{i+1:02d}.png";p2=f"v9-multi-{seed}-{i+1:02d}.png";before.save(out/p1);after.save(out/p2)
            multi_rows.append(dict(prompt=prompt,label=label.rstrip(" *")+(" *" if pair in MULTI_HOLD else ""),pair=pair,style=style,seed=seed,heldout=pair in MULTI_HOLD,before=p1,after=p2,before_proxy=proxy(before,pair) if style=="dark" else None,after_proxy=proxy(after,pair) if style=="dark" else None))
    grid(multi_rows,len(cases),"uria-v9-multi.png","URIA V8 vs V9 / RAW 64px TWO OBJECTS / SEED701 / * HELD-OUT")
    return shapes,objects,template_rows,multi_rows
def object_summary(rows):
    out={}
    for ver in ("before","after"):
        out[ver]={}
        for label,group in (("all",rows),("heldout",[r for r in rows if r["heldout"]])):
            a=[r[ver+"_diagnostic"] for r in group];out[ver][label]={"n":len(a),"kind_ok":sum(x["kind_ok"] for x in a),"position_ok":sum(x["position_ok"] for x in a),"both":sum(x["kind_ok"] and x["position_ok"] for x in a),"mean_expected_mae":sum(x["expected_rgb_mae"] for x in a)/len(a)}
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument("--v8",required=True);p.add_argument("--out",required=True);p.add_argument("--prior-images");p.add_argument("--steps",type=int,default=2400);p.add_argument("--threads",type=int,default=2);p.add_argument("--smoke",action="store_true");a=p.parse_args()
    assert 1<=a.steps<=2400 and 1<=a.threads<=4
    torch.set_num_threads(a.threads);torch.manual_seed(SEED);torch.use_deterministic_algorithms(True,warn_only=True)
    old=load(a.v8);m=transfer(old);start_hash=tensor_hash(m);start=time.monotonic();bar=schedule(CFG);g=torch.Generator().manual_seed(SEED)
    heads=torch.nn.ModuleList([torch.nn.Linear(96,8),torch.nn.Linear(96,3),torch.nn.Linear(96,4)]);opt=torch.optim.AdamW(list(m.parameters())+list(heads.parameters()),lr=7e-5,foreach=False);logs=[];ranks=[];auxs=[];equivs=[];n=6 if a.smoke else a.steps;counts=dict(shape=0,object=0,scene=0,multi=0)
    for s in range(n):
        m.train();x,t,w,kinds,cl,po,co,sc,sp,shift=batch(s);opt.zero_grad(set_to_none=True);l,r,aux,equiv=loss(m,heads,x,t,w,kinds,cl,po,co,sc,sp,shift,bar,g,s);l.backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters())+list(heads.parameters()),1,error_if_nonfinite=True);opt.step();logs.append(float(l.detach()));ranks.append(float(r));auxs.append(float(aux));equivs.append(float(equiv))
        for k in kinds:counts[k]+=1
        if (s+1)%100==0 or s+1==n:print("URIA_V9",s+1,n,"loss",sum(logs[-100:])/len(logs[-100:]),"rank",sum(ranks[-100:])/len(ranks[-100:]),"sec",time.monotonic()-start,flush=True)
    train_seconds=time.monotonic()-start;assert tensor_hash(m)!=start_hash
    if a.smoke:
        z=sample(m,tokenize("цветущее дерево сакуры справа")[None],steps=4);assert torch.isfinite(z).all() and z.shape==(1,3,64,64)
        print("V9_SMOKE",PARAMS,"native",list(z.shape),"counts",counts,"rank",sum(ranks),"aux",sum(auxs),"equiv",sum(equivs),flush=True);return
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False);del opt
    path=out/"uria-21m-v9-multi-fp16.pt";final_hash=tensor_hash(m)
    torch.save(dict(format="uria-pixel-ddpm-x0-v9-native64",model="Synthesis Uria V9 compact native64 multi",origin="continued_verified_own_V8",config=asdict(CFG),weights={k:v.detach().cpu().half() for k,v in m.state_dict().items()},tokenizer=TOKENIZER,training_steps=n,previous_checkpoint_sha256=V8_SHA),path)
    m.load_state_dict(torch.load(path,weights_only=True,map_location="cpu")["weights"])
    shapes,objects,templates,multi=previews(m,old,out,Path(a.prior_images));summary={}
    for k in ("v3","before","after"):summary[k]=summarize([dict(heldout=x["heldout"],diagnostic=x[k+"_diagnostic"]) for x in shapes])
    report=dict(model="Uria V9 native64 multi-object candidate",parameters=PARAMS,config=asdict(CFG),tokenizer=TOKENIZER,parent_checkpoint_sha256=V8_SHA,start_weights_sha=start_hash,trained_fp32_weights_sha=final_hash,saved_checkpoint_sha256=sha_file(path),reloaded_fp16_as_fp32_weights_sha=tensor_hash(m),checkpoint_bytes=path.stat().st_size,training_steps=n,batch=2,training_images_seen=n*2,counts=counts,training_seed=SEED,training_object_combos=len(TRAIN),heldout_object_combinations=sorted(HOLD),optimizer_state_saved=False,train_seconds=train_seconds,total_seconds=time.monotonic()-start,loss_first=logs[0],loss_last=logs[-1],rank_mean=sum(ranks)/len(ranks),aux_mean=sum(auxs)/len(auxs),equivariance_mean=sum(equivs)/len(equivs),training_only_auxiliary_heads=8*96+8+3*96+3+4*96+4,shape_diagnostics=summary,object_template_diagnostics=object_summary(templates),shape_samples=shapes,object_samples=objects,template_samples=templates,multi_samples=multi,multi_training_combinations=len(MULTI_TRAIN),multi_heldout_combinations=sorted(MULTI_HOLD),multi_proxy_summary={k:{"count":sum(x["style"]=="dark" for x in multi),"both":sum(x[k+"_proxy"]["both"] for x in multi if x["style"]=="dark"),"heldout_both":sum(x[k+"_proxy"]["both"] for x in multi if x["style"]=="dark" and x["heldout"])} for k in ("before","after")},peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,limitations="Template RGB similarity is a rough transparent proxy using synthetic references; cannot establish real object understanding. Inspect raw images. No automatic promotion.")
    (out/"report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print("URIA_V9_FINAL",json.dumps({k:v for k,v in report.items() if not k.endswith("samples")},ensure_ascii=False),flush=True)
if __name__=="__main__":main()
