"""V7: supervised class/position disentanglement for learned free text, own V6 continuation."""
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
from conditional_v2 import sha_file,diagnostic,summarize
from curriculum_v5 import choose,PROBES
from train import tensor_hash,to_png,PROMPTS
V6_SHA="ed82586ffa828323eca85ef2bed32fd2c388593f2db68ced3a44432f4ae66a8d"
SEED=607321
def load(path):
    assert sha_file(path)==V6_SHA
    ck=torch.load(path,map_location="cpu",weights_only=True)
    assert ck["format"]=="uria-pixel-ddpm-x0-v6-native64" and ck["config"]==asdict(CFG) and ck["tokenizer"]==TOKENIZER
    m=Uria(CFG);m.load_state_dict(ck["weights"],strict=True)
    assert tensor_hash(m)=="6a55fb222fc855becafd5261473ee6cc72f949c2ac6e9de3a7717c1c32f1abdc"
    assert sum(p.numel() for p in m.parameters())==PARAMS
    return m
def batch(step,b=2):
    xs=[];labels=[];wrong=[];types=[];class_ids=[];pos_ids=[];color_ids=[];sameclass=[];samepos=[]
    for j in range(b):
        idx=step*b+j;seed=(SEED<<24)+idx+400000000;cycle,slot=divmod(idx,10)
        kind="shape" if slot in (0,3,6,8) else "scene" if slot==9 else "object"
        k=cycle*(4 if kind=="shape" else 1 if kind=="scene" else 5)+sum(1 for q in range(slot) if ("shape" if q in (0,3,6,8) else "scene" if q==9 else "object")==kind)
        if kind=="shape":
            combo=choose(SHAPE_TRAIN,k,7000);x=shape_draw(combo,seed,64);text=shape_caption(combo,seed);negative=text
            color,sh,pos=combo;class_ids.append(("круг","квадрат","треугольник").index(sh)+5);pos_ids.append(("слева","поцентру","справа").index(pos));color_ids.append(("красный","зелёный","синий","жёлтый").index(color));sameclass.append(tokenize(text));samepos.append(tokenize(text))
        elif kind=="object":
            combo=choose(TRAIN,k,8000);x=object_draw(combo,seed);text=object_caption(combo,seed)
            class_ids.append(KINDS.index(combo[0]));pos_ids.append(POS.index(combo[1]));color_ids.append(-1)
            other_pos=sorted(c for c in TRAIN if c[0]==combo[0] and c[1]!=combo[1])
            other_kind=sorted(c for c in TRAIN if c[0]!=combo[0] and c[1]==combo[1])
            sameclass.append(tokenize(object_caption(other_pos[k%len(other_pos)],seed+17)))
            samepos.append(tokenize(object_caption(other_kind[k%len(other_kind)],seed+89)))
            # Same position, wrong object: forces discrimination beyond position and shared foreground.
            other=sorted(c for c in TRAIN if c[1]==combo[1] and c[0]!=combo[0]);negative=object_caption(other[k%len(other)],seed)
        else:
            combo=choose(SCENE_TRAIN,k,9000);x=scene(combo,seed);text=scene_caption(combo,seed);negative=text
            class_ids.append(-1);pos_ids.append(-1);color_ids.append(-1);sameclass.append(tokenize(text));samepos.append(tokenize(text))
        xs.append(x);labels.append(tokenize(text));wrong.append(tokenize(negative));types.append(kind)
    return torch.stack(xs),torch.stack(labels),torch.stack(wrong),types,torch.tensor(class_ids),torch.tensor(pos_ids),torch.tensor(color_ids),torch.stack(sameclass),torch.stack(samepos)
def grouped_error(pred,target,mask):
    e=(pred-target).square().mean(1,keepdim=True)
    fg=(e*mask).sum((1,2,3))/mask.sum((1,2,3)).clamp_min(1)
    bg=(e*(1-mask)).sum((1,2,3))/(1-mask).sum((1,2,3)).clamp_min(1)
    return fg+.45*bg
def text_vec(m,tokens):
    mask=tokens.ne(0).unsqueeze(-1)
    return m.text((m.embed(tokens)*mask).sum(1)/mask.sum(1).clamp(min=1))
def loss(m,heads,images,labels,wrong,types,classes,positions,colors,sameclass,samepos,bar,g,step):
    full_labels=labels
    b=len(images);r=torch.rand(b,generator=g)
    t=torch.where(r<.2,torch.randint(0,200,(b,),generator=g),torch.where(r<.35,torch.randint(200,650,(b,),generator=g),torch.randint(650,1000,(b,),generator=g)))
    a=bar[t,None,None,None];eps=torch.randn(images.shape,generator=g);x=a.sqrt()*images+(1-a).sqrt()*eps
    drop=torch.rand(b,generator=g)<.10;labels=labels.clone();labels[drop]=0
    pred=m(x,t,labels);obj=torch.tensor([k=="object" for k in types],dtype=torch.bool)
    foreground=(images.max(1,keepdim=True).values>-.33).float()
    # Shape/object foreground contribution is normalized by its actual area, preventing tiny details vanishing.
    normal=(pred-images).square().mean((1,2,3));gerr=grouped_error(pred,images,foreground)
    is_scene=torch.tensor([k=="scene" for k in types]);is_shape=torch.tensor([k=="shape" for k in types])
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
    return pix+.45*edge+.20*rank+aux,rank.detach(),aux.detach()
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
            p1=f"v6-shape-{seed}-{i+1:02d}.png";p2=f"v7-shape-{seed}-{i+1:02d}.png";before.save(out/p1);after.save(out/p2)
            v3file=f"v3-shape-{seed}-{i+1:02d}.png";v3=Image.open(prior/v3file).convert("RGB");v3.save(out/v3file)
            shapes.append(dict(prompt=prompt,label=label,heldout=i>=4,seed=seed,v3=v3file,v3_diagnostic=diagnostic(v3,prompt),before=p1,after=p2,before_diagnostic=diagnostic(before.resize((32,32),Image.Resampling.NEAREST),prompt),after_diagnostic=diagnostic(after.resize((32,32),Image.Resampling.NEAREST),prompt)))
        for i,(prompt,label,kind) in enumerate(PROBES):
            before=to_png(sample(old,tokenize(prompt)[None],seed=seed)[0]);after=to_png(sample(m,tokenize(prompt)[None],seed=seed)[0])
            p1=f"v6-object-{seed}-{i+1:02d}.png";p2=f"v7-object-{seed}-{i+1:02d}.png";before.save(out/p1);after.save(out/p2)
            objects.append(dict(prompt=prompt,label=label,kind=kind,heldout="*" in label,seed=seed,before=p1,after=p2))
        # Objective template proxy on all 15 class-position combinations, both seeds.
        for k in KINDS:
            for pos in POS:
                prompt=k+" "+pos;ix=len(template_rows);before=to_png(sample(old,tokenize(prompt)[None],seed=seed)[0]);after=to_png(sample(m,tokenize(prompt)[None],seed=seed)[0])
                f1=f"template-v6-{ix:02d}.png";f2=f"template-v7-{ix:02d}.png";before.save(out/f1);after.save(out/f2)
                template_rows.append(dict(prompt=prompt,seed=seed,heldout=(k,pos) in HOLD,before=f1,after=f2,before_diagnostic=diagnostic_object(before,(k,pos)),after_diagnostic=diagnostic_object(after,(k,pos))))
    def grid(rows,n,name,header,three=False):
        pitch=590 if three else 410;g=Image.new("RGB",(1040,((n+3)//4)*pitch+50),(20,24,28));d=ImageDraw.Draw(g);font=ImageFont.truetype("DejaVuSans.ttf",14);title=ImageFont.truetype("DejaVuSans-Bold.ttf",20);d.text((12,8),header,font=title,fill=(235,240,240))
        for i,r in enumerate(rows[:n]):
            x=i%4*260;y=i//4*pitch+42;d.text((x+9,y),r["label"],font=font,fill=(151,230,202))
            for j,k in enumerate(("v3","before","after") if three else ("before","after")):d.text((x+5,y+30+j*185),("V3","V6","V7")[j] if three else ("V6","V7")[j],font=font,fill=(220,220,220));g.paste(Image.open(out/r[k]).resize((176,176),Image.Resampling.NEAREST),(x+66,y+23+j*185))
        g.save(out/name)
    grid(shapes,8,"uria-v7-shapes.png","URIA V3 32px vs V6/V7 64px / SHAPE RETENTION / SEED701",True)
    grid(objects,len(PROBES),"uria-v7-objects.png","URIA V6 vs V7 / RAW 64px OBJECTS / SEED701 / * HELD-OUT")
    return shapes,objects,template_rows
def object_summary(rows):
    out={}
    for ver in ("before","after"):
        out[ver]={}
        for label,group in (("all",rows),("heldout",[r for r in rows if r["heldout"]])):
            a=[r[ver+"_diagnostic"] for r in group];out[ver][label]={"n":len(a),"kind_ok":sum(x["kind_ok"] for x in a),"position_ok":sum(x["position_ok"] for x in a),"both":sum(x["kind_ok"] and x["position_ok"] for x in a),"mean_expected_mae":sum(x["expected_rgb_mae"] for x in a)/len(a)}
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument("--v6",required=True);p.add_argument("--out",required=True);p.add_argument("--prior-images");p.add_argument("--steps",type=int,default=3000);p.add_argument("--threads",type=int,default=2);p.add_argument("--smoke",action="store_true");a=p.parse_args()
    assert 1<=a.steps<=3000 and 1<=a.threads<=4
    torch.set_num_threads(a.threads);torch.manual_seed(SEED);torch.use_deterministic_algorithms(True,warn_only=True)
    m=load(a.v6);start_hash=tensor_hash(m);start=time.monotonic();bar=schedule(CFG);g=torch.Generator().manual_seed(SEED)
    heads=torch.nn.ModuleList([torch.nn.Linear(96,8),torch.nn.Linear(96,3),torch.nn.Linear(96,4)]);opt=torch.optim.AdamW(list(m.parameters())+list(heads.parameters()),lr=8e-5,foreach=False);logs=[];ranks=[];auxs=[];n=4 if a.smoke else a.steps;counts=dict(shape=0,object=0,scene=0)
    for s in range(n):
        m.train();x,t,w,kinds,cl,po,co,sc,sp=batch(s);opt.zero_grad(set_to_none=True);l,r,aux=loss(m,heads,x,t,w,kinds,cl,po,co,sc,sp,bar,g,s);l.backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters())+list(heads.parameters()),1,error_if_nonfinite=True);opt.step();logs.append(float(l.detach()));ranks.append(float(r));auxs.append(float(aux))
        for k in kinds:counts[k]+=1
        if (s+1)%100==0 or s+1==n:print("URIA_V7",s+1,n,"loss",sum(logs[-100:])/len(logs[-100:]),"rank",sum(ranks[-100:])/len(ranks[-100:]),"sec",time.monotonic()-start,flush=True)
    train_seconds=time.monotonic()-start;assert tensor_hash(m)!=start_hash
    if a.smoke:
        z=sample(m,tokenize("цветущее дерево сакуры справа")[None],steps=4);assert torch.isfinite(z).all() and z.shape==(1,3,64,64)
        print("V7_SMOKE",PARAMS,"native",list(z.shape),"counts",counts,"rank",sum(ranks),"aux",sum(auxs),flush=True);return
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False);del opt;old=load(a.v6)
    path=out/"uria-20m-v7-composition-fp16.pt";final_hash=tensor_hash(m)
    torch.save(dict(format="uria-pixel-ddpm-x0-v7-native64",model="Synthesis Uria V7 compact native64 composition",origin="continued_verified_own_V6",config=asdict(CFG),weights={k:v.detach().cpu().half() for k,v in m.state_dict().items()},tokenizer=TOKENIZER,training_steps=n,previous_checkpoint_sha256=V6_SHA),path)
    m.load_state_dict(torch.load(path,weights_only=True,map_location="cpu")["weights"])
    shapes,objects,templates=previews(m,old,out,Path(a.prior_images));summary={}
    for k in ("v3","before","after"):summary[k]=summarize([dict(heldout=x["heldout"],diagnostic=x[k+"_diagnostic"]) for x in shapes])
    report=dict(model="Uria V7 native64 composition candidate",parameters=PARAMS,config=asdict(CFG),tokenizer=TOKENIZER,parent_checkpoint_sha256=V6_SHA,start_weights_sha=start_hash,trained_fp32_weights_sha=final_hash,saved_checkpoint_sha256=sha_file(path),reloaded_fp16_as_fp32_weights_sha=tensor_hash(m),checkpoint_bytes=path.stat().st_size,training_steps=n,batch=2,training_images_seen=n*2,counts=counts,training_seed=SEED,training_object_combos=len(TRAIN),heldout_object_combinations=sorted(HOLD),optimizer_state_saved=False,train_seconds=train_seconds,total_seconds=time.monotonic()-start,loss_first=logs[0],loss_last=logs[-1],rank_mean=sum(ranks)/len(ranks),aux_mean=sum(auxs)/len(auxs),training_only_auxiliary_heads=8*96+8+3*96+3+4*96+4,shape_diagnostics=summary,object_template_diagnostics=object_summary(templates),shape_samples=shapes,object_samples=objects,template_samples=templates,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,limitations="Template RGB similarity is a rough transparent proxy using synthetic references; cannot establish real object understanding. Inspect raw images. No automatic promotion.")
    (out/"report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print("URIA_V7_FINAL",json.dumps({k:v for k,v in report.items() if not k.endswith("samples")},ensure_ascii=False),flush=True)
if __name__=="__main__":main()
