"""Uria V2: conditioning-focused continuation of verified V1.
No foreign data, weights, procedural postprocessing, or architecture change.
"""
import argparse,hashlib,json,math,random,time,resource
from dataclasses import replace,asdict
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import torch
from torch.nn import functional as F
from uria import TARGET,Uria,schedule,noise_loss
from shapes import draw,tokens,TRAIN,HOLDOUT,VOCAB,COLORS
from train import tensor_hash,to_png,PROMPTS,validation

V1_SHA="726e3f1f1ded3b766d730e5529cf6b7f0c8c7a1c7f156fedf60d3d294cf3ad2c"
PARAMS=58_579_683
V2_SEED=102047
def sha_file(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()
def load_v1(path):
    if sha_file(path)!=V1_SHA:raise ValueError("V1 checkpoint SHA mismatch")
    ck=torch.load(path,map_location="cpu",weights_only=True)
    cfg=replace(TARGET,resolution=32)
    if ck.get("format")!="uria-pixel-ddpm-v1" or ck.get("origin")!="random_initialization" or ck.get("config")!=asdict(cfg) or ck.get("vocab")!=VOCAB:
        raise ValueError("V1 checkpoint format/config mismatch")
    m=Uria(cfg);m.load_state_dict(ck["weights"],strict=True)
    assert sum(p.numel() for p in m.parameters() if p.requires_grad)==PARAMS
    return m

def balanced_batch(step,n,seed):
    # Every consecutive 32 images contains each training composition exactly once.
    combos=[];images=[]
    for j in range(n):
        idx=step*n+j;epoch,slot=divmod(idx,len(TRAIN))
        order=list(TRAIN);random.Random(seed+epoch).shuffle(order)
        combo=order[slot];combos.append(combo)
        images.append(draw(combo,(seed<<24)+idx+100_000_000,32))
    return torch.stack(images),torch.stack([tokens(" ".join(c)) for c in combos])

def conditional_loss(model,images,labels,abar,step,g):
    b=len(images)
    # Low/mid noise more often to improve fine detail and conditional shape; retain high-noise training.
    regime=torch.rand((b,),generator=g)
    lo=torch.randint(0,151,(b,),generator=g)
    mid=torch.randint(151,651,(b,),generator=g)
    high=torch.randint(651,1000,(b,),generator=g)
    t=torch.where(regime<.25,lo,torch.where(regime<.75,mid,high))
    eps=torch.randn(images.shape,generator=g)
    a=abar[t,None,None,None];noisy=a.sqrt()*images+(1-a).sqrt()*eps
    drop=torch.rand((b,),generator=g)<.12
    conditioned=labels.clone();conditioned[drop]=0 # train genuine unconditional branch for CFG
    pred=model(noisy,t,conditioned)
    correct=(pred-eps).square().mean(dim=(1,2,3))
    # Weight early detail; small equivalent clean-image loss weight for middle noise only.
    mid_weight=1+.6*((1-a[:,0,0,0])/a[:,0,0,0]).clamp(0,2)
    weight=torch.where(t<=150,torch.full_like(correct,1.5),torch.where(t<=650,mid_weight,torch.ones_like(correct)))
    reconstruction=(correct*weight).mean()
    rank=correct.new_zeros(())
    # Contrastive rank: wrong label is another valid TRAIN composition in same batch.
    # This never adds a held-out positive pair, and never trains a caption to produce a canned image.
    if step%4==0:
        wrong=labels.roll(1,dims=0)
        keep=(~drop)&(t>=151)&(t<=650)&(wrong!=labels).any(1)
        if bool(keep.any()):
            negative=(model(noisy[keep],t[keep],wrong[keep])-eps[keep]).square().mean((1,2,3))
            rank=F.relu(.02+correct[keep]-negative).mean()
    return reconstruction+.10*rank,correct.mean().detach(),rank.detach(),int(drop.sum())

@torch.no_grad()
def guided_sample(model,labels,steps=32,seed=701,scale=1.0):
    model.eval();cfg=model.cfg
    g=torch.Generator().manual_seed(seed);a_bar=schedule(cfg)
    ts=torch.linspace(cfg.diffusion_steps-1,0,steps).round().long().tolist()
    x=torch.randn((len(labels),3,cfg.resolution,cfg.resolution),generator=g)
    for i,t in enumerate(ts):
        a=a_bar[t];prev=a_bar[ts[i+1]] if i+1<len(ts) else x.new_tensor(1)
        time_ids=torch.full((len(x),),t)
        if scale==1.0:pred=model(x,time_ids,labels)
        else:
            uncond,cond=model(torch.cat((x,x)),torch.cat((time_ids,time_ids)),torch.cat((torch.zeros_like(labels),labels))).chunk(2)
            pred=uncond+scale*(cond-uncond)
        x0=((x-(1-a).sqrt()*pred)/a.sqrt()).clamp(-1,1)
        eps=(x-a.sqrt()*x0)/(1-a).sqrt().clamp(min=1e-8)
        x=prev.sqrt()*x0+(1-prev).sqrt()*eps
    return x.clamp(-1,1)

def largest_component(mask):
    h,w=mask.shape;seen=np.zeros_like(mask,dtype=bool);best=[]
    for y,x in zip(*np.where(mask)):
        if seen[y,x]:continue
        stack=[(int(y),int(x))];seen[y,x]=True;group=[]
        while stack:
            yy,xx=stack.pop();group.append((yy,xx))
            for ny,nx in ((yy-1,xx),(yy+1,xx),(yy,xx-1),(yy,xx+1)):
                if 0<=ny<h and 0<=nx<w and mask[ny,nx] and not seen[ny,nx]:
                    seen[ny,nx]=True;stack.append((ny,nx))
        if len(group)>len(best):best=group
    out=np.zeros_like(mask,dtype=bool)
    for y,x in best:out[y,x]=True
    return out

def diagnostic(image,prompt):
    """Transparent heuristic on raw image; not a learned evaluator or acceptance of semantic quality."""
    x=np.asarray(image.convert("RGB"),dtype=np.float32)/255
    bright=x.max(2);lo=float(np.percentile(bright,30));hi=float(np.percentile(bright,95))
    mask=largest_component(bright>max(.18,lo+.48*(hi-lo)))
    n=int(mask.sum());expected=prompt.split()
    if not 15<=n<=450:return dict(color_ok=False,position_ok=False,shape_ok=False,component_pixels=n,reason="no usable foreground component")
    ys,xs=np.where(mask);cx=float(xs.mean()/31)
    pos="слева" if cx<.37 else "справа" if cx>.63 else "поцентру"
    # Compare normalized foreground mean color against exact synthetic palette; reject near-gray.
    rgb=x[mask].mean(0);chroma=float(rgb.max()-rgb.min())
    u=rgb/(np.linalg.norm(rgb)+1e-6)
    dists={k:float(np.linalg.norm(u-(np.array(v)/np.linalg.norm(v)))) for k,v in COLORS.items()}
    ranked=sorted(dists,key=dists.get)
    color=ranked[0] if chroma>=.12 and dists[ranked[0]]<=.40 else "unknown"
    crop=mask[ys.min():ys.max()+1,xs.min():xs.max()+1]
    obs=np.asarray(Image.fromarray((crop*255).astype(np.uint8)).resize((24,24),Image.Resampling.NEAREST))>127
    overlaps={}
    for shape in ("круг","квадрат","треугольник"):
        ref=Image.new("L",(24,24));d=ImageDraw.Draw(ref)
        if shape=="круг":d.ellipse((0,0,23,23),fill=255)
        elif shape=="квадрат":d.rectangle((0,0,23,23),fill=255)
        else:d.polygon([(12,0),(0,23),(23,23)],fill=255)
        ref=np.asarray(ref)>127
        overlaps[shape]=float((obs&ref).sum()/max(1,(obs|ref).sum()))
    ranked_shapes=sorted(overlaps,key=overlaps.get,reverse=True)
    shape=ranked_shapes[0] if overlaps[ranked_shapes[0]]>=.65 and overlaps[ranked_shapes[0]]-overlaps[ranked_shapes[1]]>=.035 else "unknown"
    return dict(color=color,position=pos,shape=shape,color_ok=color==expected[0],position_ok=pos==expected[2],shape_ok=shape==expected[1],component_pixels=n,center_x=cx,mean_rgb=rgb.tolist(),color_distance=dists[ranked[0]],shape_iou=overlaps)

def previews(model,out,prefix,scale,seeds=(701,702),steps=32):
    rows=[]
    for seed in seeds:
        for i,(prompt,label) in enumerate(PROMPTS):
            image=to_png(guided_sample(model,tokens(prompt)[None],steps=steps,seed=seed,scale=scale)[0])
            filename=f"{prefix}-seed{seed}-{i+1:02d}.png";image.save(out/filename)
            rows.append(dict(prompt=prompt,label=label,heldout=i>=4,seed=seed,filename=filename,scale=scale,diagnostic=diagnostic(image,prompt)))
    return rows

def summarize(rows):
    result={}
    for kind,subset in (("all",rows),("train-combo",[x for x in rows if not x["heldout"]]),("heldout-combo",[x for x in rows if x["heldout"]])):
        result[kind]={"count":len(subset)}
        for key in ("color_ok","position_ok","shape_ok"):result[kind][key]=sum(bool(x["diagnostic"][key]) for x in subset)
        result[kind]["all_three"]=sum(all(x["diagnostic"][k] for k in ("color_ok","position_ok","shape_ok")) for x in subset)
    return result

def collage(out,base,conditioned,guided):
    cell=260;size=160;w=4*cell;h=2*550+55
    im=Image.new("RGB",(w,h),(20,24,28));d=ImageDraw.Draw(im)
    try:font=ImageFont.truetype("DejaVuSans.ttf",14);title=ImageFont.truetype("DejaVuSans-Bold.ttf",20)
    except OSError:font=title=ImageFont.load_default()
    d.text((16,12),"URIA 58M / RAW 32x32 SEED 701 / V1 vs V2 / * HELD-OUT",font=title,fill=(235,240,240))
    for i,(_,label) in enumerate(PROMPTS):
        x=(i%4)*cell;y=(i//4)*550+49;d.text((x+10,y+3),label,font=font,fill=(151,230,202))
        for j,(rows,cap) in enumerate(((base,"V1"),(conditioned,"V2"),(guided,"V2 CFG 2"))):
            yy=y+27+j*173
            d.text((x+5,yy+7),cap,font=font,fill=(200,208,211))
            im.paste(Image.open(out/rows[i]["filename"]).resize((size,size),Image.Resampling.NEAREST),(x+87,yy))
    im.save(out/"uria-v2-comparison.png")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--v1",required=True);p.add_argument("--out",required=True)
    p.add_argument("--steps",type=int,default=1500);p.add_argument("--threads",type=int,default=2)
    p.add_argument("--smoke",action="store_true");a=p.parse_args()
    if not 1<=a.steps<=1800 or not 1<=a.threads<=4:raise ValueError("Bounded V2 config")
    torch.manual_seed(V2_SEED);torch.set_num_threads(a.threads);torch.use_deterministic_algorithms(True,warn_only=True)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    m=load_v1(a.v1);cfg=m.cfg;start_hash=tensor_hash(m);start=time.monotonic()
    assert start_hash=="461ecb7e9a92f7f8f0b4a4abeb6a9c551eb0924fb7ef398ade05aca93831067e"
    if a.smoke:
        x,t=balanced_batch(0,4,V2_SEED)
        g=torch.Generator().manual_seed(V2_SEED)
        opt=torch.optim.AdamW(m.parameters(),lr=1e-4,foreach=False)
        opt.zero_grad(set_to_none=True);l,n,r,d=conditional_loss(m,x,t,schedule(cfg),0,g);l.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
        gen=guided_sample(m,tokens("красный круг слева")[None],steps=4,scale=2)
        assert torch.isfinite(gen).all() and gen.shape==(1,3,32,32) and tensor_hash(m)!=start_hash
        print("V2_SMOKE",json.dumps(dict(parameters=PARAMS,verified_v1_sha=V1_SHA,step_loss=float(l.detach()),rank_loss=float(r),drop_count=d,noise_mse=float(n),seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,generated_shape=list(gen.shape),readiness="mechanics only")))
        return
    base=previews(m,out,"v1",1.0)
    val0=validation(m,cfg,"validation");hold0=validation(m,cfg,"heldout")
    opt=torch.optim.AdamW(m.parameters(),lr=1e-4,foreach=False)
    abar=schedule(cfg);g=torch.Generator().manual_seed(V2_SEED)
    train_start=time.monotonic();losses=[];raw_losses=[];rank_losses=[];drops=0
    for step in range(a.steps):
        m.train();x,t=balanced_batch(step,4,V2_SEED)
        opt.zero_grad(set_to_none=True);l,n,r,d=conditional_loss(m,x,t,abar,step,g)
        l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
        losses.append(float(l.detach()));raw_losses.append(float(n));rank_losses.append(float(r));drops+=d
        if (step+1)%100==0 or step+1==a.steps:
            print("URIA_V2 STEP",step+1,"/",a.steps,"weighted",round(sum(losses[-100:])/len(losses[-100:]),6),"raw_MSE",round(sum(raw_losses[-100:])/len(raw_losses[-100:]),6),"rank",round(sum(rank_losses[-100:])/len(rank_losses[-100:]),6),"sec",round(time.monotonic()-train_start,1),flush=True)
    train_seconds=time.monotonic()-train_start
    final_hash=tensor_hash(m);assert final_hash!=start_hash
    val1=validation(m,cfg,"validation");hold1=validation(m,cfg,"heldout")
    del opt
    path=out/"uria-58m-v2-candidate-fp16.pt"
    torch.save(dict(format="uria-pixel-ddpm-v1",model="Synthesis Uria V2 candidate",origin="continued_verified_own_V1",config=asdict(cfg),
      weights={k:v.detach().cpu().half() for k,v in m.state_dict().items()},vocab=VOCAB,training_steps=a.steps,previous_checkpoint_sha256=V1_SHA),path)
    saved_sha=sha_file(path);m.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["weights"])
    stored_hash=tensor_hash(m)
    unguided=previews(m,out,"v2-unguided",1.0);guided=previews(m,out,"v2-guided",2.0)
    collage(out,base,unguided,guided)
    report=dict(model="Synthesis Uria 58M V2 candidate",origin="continued_verified_own_V1",parameters=PARAMS,config=asdict(cfg),previous_checkpoint_sha256=V1_SHA,
        start_weights_sha=start_hash,trained_fp32_weights_sha=final_hash,saved_checkpoint_sha256=saved_sha,reloaded_fp16_as_fp32_weights_sha=stored_hash,
        checkpoint_bytes=path.stat().st_size,optimizer_state_saved=False,fresh_optimizer=True,
        training_steps=a.steps,batch=4,training_images_seen=a.steps*4,training_combinations=len(TRAIN),heldout_combinations=[list(x) for x in sorted(HOLDOUT)],
        methods="balanced combinations, new deterministic seeds, 12% prompt dropout, stratified timestep noise, low/mid detail weighting, small wrong-caption contrastive rank margin every fourth update; CFG preview only",
        train_seconds=round(train_seconds,3),total_seconds=round(time.monotonic()-start,3),training_seed=V2_SEED,drop_count=drops,
        train_weighted_loss_first=losses[0],train_weighted_loss_last=losses[-1],train_noise_mse_first=raw_losses[0],train_noise_mse_last=raw_losses[-1],
        validation_noise_mse_before=val0,validation_noise_mse_after=val1,heldout_noise_mse_before=hold0,heldout_noise_mse_after=hold1,
        diagnostic_explanation="Largest thresholded foreground component, palette nearest color, centroid x threshold .37/.63 and shape bounding-box template IoU threshold .65. Heuristic only; inspect raw generated PNGs. Three correct attributes required for all_three.",
        v1=summarize(base),v2_unguided=summarize(unguided),v2_guided=summarize(guided),samples={"v1":base,"v2_unguided":unguided,"v2_guided":guided},
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,readiness="Experimental candidate only, no automatic promotion. Compare same seed unguided V1/V2 and guided V2 separately.")
    (out/"report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("URIA_V2_FINAL",json.dumps({k:v for k,v in report.items() if k!="samples"},ensure_ascii=False),flush=True)
if __name__=="__main__":main()
