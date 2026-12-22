"""Independent compact Uria student predicting x0. Only our V2 teacher and synthetic training pairs."""
import argparse,json,time,resource
from dataclasses import asdict,replace
from pathlib import Path
import torch
from torch.nn import functional as F
from uria import Config,TARGET,Uria,schedule
from shapes import tokens,VOCAB,HOLDOUT,TRAIN
from train import tensor_hash,to_png,PROMPTS
from conditional_v2 import sha_file,balanced_batch,diagnostic,summarize,previews,collage
from PIL import Image,ImageDraw,ImageFont
V2_SHA="51689249b97e30f32093db1f9f98e3760a3b97226929525255b4e5547182a088"
PARAMS=20_871_843
CFG=Config(base=72,cond=192,vocab=16)
SEED=203071
def teacher(path):
    if sha_file(path)!=V2_SHA:raise ValueError("V2 checksum")
    ck=torch.load(path,map_location="cpu",weights_only=True)
    cfg=replace(TARGET,resolution=32)
    assert ck["config"]==asdict(cfg) and ck["vocab"]==VOCAB and ck["origin"]=="continued_verified_own_V1"
    m=Uria(cfg);m.load_state_dict(ck["weights"],strict=True);m.eval();m.requires_grad_(False)
    assert tensor_hash(m)=="73e21883f4f8a18d2497ba6c4e65d10b0fae29e18594e11b13235228edb98ad7"
    return m

def loss(m,tch,images,labels,abar,step,g):
    b=len(images)
    r=torch.rand(b,generator=g)
    t=torch.where(r<.25,torch.randint(0,250,(b,),generator=g),torch.where(r<.5,torch.randint(250,650,(b,),generator=g),torch.randint(650,1000,(b,),generator=g)))
    a=abar[t,None,None,None];eps=torch.randn(images.shape,generator=g)
    xt=a.sqrt()*images+(1-a).sqrt()*eps
    drop=torch.rand(b,generator=g)<.10
    labels=labels.clone();labels[drop]=0
    pred=m(xt,t,labels)
    # Foreground balancing keeps the tiny labeled object from vanishing into background.
    weight=1+3*(images.max(1,keepdim=True).values>-.15).float()
    pixel=((pred-images).square()*weight).mean()
    dx=F.l1_loss(pred[:,:,:,1:]-pred[:,:,:,:-1],images[:,:,:,1:]-images[:,:,:,:-1])
    dy=F.l1_loss(pred[:,:,1:,:]-pred[:,:,:-1,:],images[:,:,1:,:]-images[:,:,:-1,:])
    # Teacher noise prediction converted into x0 only in sufficiently high SNR range.
    # Do not distill unreliable near-zero SNR errors or V2's colored noise generation.
    kd=pred.new_zeros(())
    ids=(t<=400)&(~drop)
    if step%2==0 and bool(ids.any()):
        with torch.no_grad():
            tc=tch(xt[ids],t[ids],labels[ids]);target=((xt[ids]-(1-a[ids]).sqrt()*tc)/a[ids].sqrt()).clamp(-1,1)
        kd=F.mse_loss(pred[ids],target)
    return pixel+.12*(dx+dy)+.05*kd,pixel.detach(),kd.detach()

@torch.no_grad()
def sample_x0(m,labels,steps=32,seed=701,scale=1.):
    m.eval();g=torch.Generator().manual_seed(seed);a_bar=schedule(m.cfg)
    ts=torch.linspace(999,0,steps).round().long().tolist()
    x=torch.randn((len(labels),3,32,32),generator=g)
    for i,t in enumerate(ts):
        a=a_bar[t];prev=a_bar[ts[i+1]] if i+1<len(ts) else x.new_tensor(1)
        ti=torch.full((len(x),),t)
        if scale==1:pred=m(x,ti,labels)
        else:
            uncond,cond=m(torch.cat((x,x)),torch.cat((ti,ti)),torch.cat((torch.zeros_like(labels),labels))).chunk(2)
            pred=uncond+scale*(cond-uncond)
        x0=pred.clamp(-1,1)
        eps=(x-a.sqrt()*x0)/(1-a).sqrt().clamp(min=1e-8)
        x=prev.sqrt()*x0+(1-prev).sqrt()*eps
    return x.clamp(-1,1)
def v3previews(m,out,prefix,scale):
    rows=[]
    for seed in (701,702):
        for i,(prompt,label) in enumerate(PROMPTS):
            image=to_png(sample_x0(m,tokens(prompt)[None],seed=seed,scale=scale)[0])
            filename=f"{prefix}-seed{seed}-{i+1:02d}.png";image.save(out/filename)
            rows.append(dict(prompt=prompt,label=label,heldout=i>=4,seed=seed,filename=filename,scale=scale,diagnostic=diagnostic(image,prompt)))
    return rows
def comparison(out,rows):
    im=Image.new("RGB",(1040,1155),(20,24,28));d=ImageDraw.Draw(im);font=ImageFont.truetype("DejaVuSans.ttf",14);title=ImageFont.truetype("DejaVuSans-Bold.ttf",20)
    d.text((16,12),"URIA / RAW 32x32 SEED 701 / V2 58M vs V3 20.9M / * HELD-OUT",font=title,fill=(235,240,240))
    for i,(_,label) in enumerate(PROMPTS):
        x=(i%4)*260;y=(i//4)*550+49;d.text((x+10,y+3),label,font=font,fill=(151,230,202))
        for j,(items,cap) in enumerate(zip(rows,("V2 CFG2","V3","V3 CFG2"))):
            yy=y+27+j*173;d.text((x+5,yy+7),cap,font=font,fill=(200,208,211))
            im.paste(Image.open(out/items[i]["filename"]).resize((160,160),Image.Resampling.NEAREST),(x+87,yy))
    im.save(out/"uria-v3-comparison.png")
def main():
    p=argparse.ArgumentParser();p.add_argument("--v2",required=True);p.add_argument("--out",required=True);p.add_argument("--steps",type=int,default=2400);p.add_argument("--threads",type=int,default=2);p.add_argument("--smoke",action="store_true");a=p.parse_args()
    assert 1<=a.steps<=2400 and 1<=a.threads<=4
    torch.set_num_threads(a.threads);torch.manual_seed(SEED);torch.use_deterministic_algorithms(True,warn_only=True)
    tch=teacher(a.v2);m=Uria(CFG);assert sum(v.numel() for v in m.parameters())==PARAMS
    start_hash=tensor_hash(m);start=time.monotonic();abar=schedule(CFG);g=torch.Generator().manual_seed(SEED)
    opt=torch.optim.AdamW(m.parameters(),lr=2e-4,foreach=False)
    n=2 if a.smoke else a.steps
    logs=[];kd_total=0
    for step in range(n):
        m.train();x,t=balanced_batch(step,4,SEED)
        opt.zero_grad(set_to_none=True);l,pix,kd=loss(m,tch,x,t,abar,step,g);l.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
        logs.append(float(l.detach()));kd_total+=float(kd)
        if (step+1)%100==0 or step+1==n:print("URIA_V3",step+1,n,"loss",sum(logs[-100:])/len(logs[-100:]),"kd",kd_total,"sec",time.monotonic()-start,flush=True)
    train_seconds=time.monotonic()-start;assert tensor_hash(m)!=start_hash
    if a.smoke:
        x=sample_x0(m,tokens("красный круг слева")[None],steps=4)
        assert torch.isfinite(x).all() and x.shape==(1,3,32,32) and kd_total>0
        print("V3_SMOKE",PARAMS,"teacher unchanged",tensor_hash(tch),"real gradient, sample",list(x.shape));return
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    path=out/"uria-20m-v3-candidate-fp16.pt";final_hash=tensor_hash(m)
    del opt
    torch.save(dict(format="uria-pixel-ddpm-x0-v3",model="Synthesis Uria 20.9M candidate",origin="random_initialization_own_V2_partial_distillation",config=asdict(CFG),weights={k:v.detach().cpu().half() for k,v in m.state_dict().items()},vocab=VOCAB,training_steps=n,teacher_checkpoint_sha256=V2_SHA),path)
    m.load_state_dict(torch.load(path,weights_only=True,map_location="cpu")["weights"])
    base=previews(tch,out,"v2-guided",2.);v3=v3previews(m,out,"v3",1.);guided=v3previews(m,out,"v3-guided",2.)
    comparison(out,(base,v3,guided))
    report=dict(model="Uria 20.9M V3 candidate",parameters=PARAMS,teacher_parameters=58579683,config=asdict(CFG),teacher_checkpoint_sha256=V2_SHA,start_weights_sha=start_hash,trained_fp32_weights_sha=final_hash,saved_checkpoint_sha256=sha_file(path),reloaded_fp16_as_fp32_weights_sha=tensor_hash(m),checkpoint_bytes=path.stat().st_size,training_steps=n,batch=4,training_images_seen=n*4,training_seed=SEED,training_combinations=len(TRAIN),heldout_combinations=[list(x) for x in sorted(HOLDOUT)],optimizer_state_saved=False,train_seconds=train_seconds,total_seconds=time.monotonic()-start,loss_first=logs[0],loss_last=logs[-1],method="x0 prediction, foreground balanced supervised pixel and edge loss, 5% own V2 high-SNR teacher loss, no postprocessing, no external models",v2_guided=summarize(base),v3_unguided=summarize(v3),v3_guided=summarize(guided),samples=dict(v2_guided=base,v3_unguided=v3,v3_guided=guided),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,readiness="Experimental only; never auto-promote. V2 and V3 objective losses are not comparable.")
    (out/"report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print("URIA_V3_FINAL",json.dumps({k:v for k,v in report.items() if k!="samples"},ensure_ascii=False),flush=True)
if __name__=="__main__":main()
