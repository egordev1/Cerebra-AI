"""V4 transfer from own trained x0 V3. Native 64x64 training; inference never calls scene renderer."""
import argparse,hashlib,json,time,random,resource
from dataclasses import replace,asdict
from pathlib import Path
import torch
from torch.nn import functional as F
from PIL import Image,ImageDraw,ImageFont
from uria import Config,Uria,schedule
from train import tensor_hash,to_png,PROMPTS
from conditional_v2 import sha_file,diagnostic,summarize
from compact_v3 import CFG as V3CFG,sample_x0
from shapes import TRAIN as SHAPES_TRAIN,draw as draw_shape,tokens as shape_tokens
from scene_v4 import TOKENIZER,VOCAB_SIZE,TRAIN,HOLD,scene,tokenize,caption,shape_caption
V3_SHA="ee036ef22d4c4aa63f4ea48fc4876eda5a5c4a847e73f1bab7631081754dfd89"
CFG=replace(V3CFG,resolution=64,vocab=VOCAB_SIZE)
SEED=304119
PARAMS=21_065_379
def load(path):
    assert sha_file(path)==V3_SHA
    ck=torch.load(path,map_location="cpu",weights_only=True)
    assert ck["format"]=="uria-pixel-ddpm-x0-v3" and ck["config"]==asdict(V3CFG)
    old=Uria(V3CFG);old.load_state_dict(ck["weights"],strict=True)
    assert tensor_hash(old)=="7d3e424ab1768e58e1a8159592a48cc4e296bfb39f2fb5e6bf795067308d32ee"
    m=Uria(CFG)
    sd=old.state_dict();embedding=m.embed.weight.detach().clone()
    embedding.mul_(.1);sd["embed.weight"]=embedding
    m.load_state_dict(sd,strict=True)
    # Learn new text embedding from own V3 shape embedding, without a lookup/parser at inference.
    texts=[];targets=[]
    for i,c in enumerate(SHAPES_TRAIN):
        v=old.embed(shape_tokens(" ".join(c))).detach().mean(0)
        for j in range(5):texts.append(tokenize(shape_caption(c,SEED+i*10+j)));targets.append(v)
        texts.append(tokenize(" ".join(c)));targets.append(v)
    texts=torch.stack(texts);targets=torch.stack(targets)
    opt=torch.optim.AdamW(m.embed.parameters(),lr=.025)
    for _ in range(160):
        mask=texts.ne(0).unsqueeze(-1)
        pred=(m.embed(texts)*mask).sum(1)/mask.sum(1).clamp(min=1)
        l=F.mse_loss(pred,targets);opt.zero_grad(set_to_none=True);l.backward();opt.step()
    print("V4_TEXT_TRANSFER_MSE",float(l.detach()),flush=True)
    assert sum(p.numel() for p in m.parameters())==PARAMS
    return old,m
def batch(step,b=2):
    images=[];labels=[];is_shape=[]
    for j in range(b):
        idx=step*b+j;seed=(SEED<<24)+idx+200000000
        # 25% shape rehearsal; all other examples are original scene pairs, balanced across compositions.
        if idx%4==0:
            k=idx//4;epoch,slot=divmod(k,len(SHAPES_TRAIN));order=list(SHAPES_TRAIN);random.Random(SEED+epoch).shuffle(order);combo=order[slot]
            images.append(draw_shape(combo,seed,64));labels.append(tokenize(shape_caption(combo,seed)));is_shape.append(True)
        else:
            k=idx-idx//4-1;epoch,slot=divmod(k,len(TRAIN));order=list(TRAIN);random.Random(SEED+epoch+10000).shuffle(order);combo=order[slot]
            images.append(scene(combo,seed));labels.append(tokenize(caption(combo,seed)));is_shape.append(False)
    return torch.stack(images),torch.stack(labels),torch.tensor(is_shape)
def loss(m,images,labels,shape,bar,g):
    b=len(images);r=torch.rand(b,generator=g)
    t=torch.where(r<.25,torch.randint(0,250,(b,),generator=g),torch.where(r<.5,torch.randint(250,650,(b,),generator=g),torch.randint(650,1000,(b,),generator=g)))
    a=bar[t,None,None,None];eps=torch.randn(images.shape,generator=g);x=a.sqrt()*images+(1-a).sqrt()*eps
    labels=labels.clone();labels[torch.rand(b,generator=g)<.10]=0
    pred=m(x,t,labels);weight=1+3*(images.max(1,keepdim=True).values>-.15).float()*shape[:,None,None,None]
    pix=((pred-images).square()*weight).mean()
    dx=F.l1_loss(pred[:,:,:,1:]-pred[:,:,:,:-1],images[:,:,:,1:]-images[:,:,:,:-1]);dy=F.l1_loss(pred[:,:,1:,:]-pred[:,:,:-1,:],images[:,:,1:,:]-images[:,:,:-1,:])
    return pix+.16*(dx+dy)
@torch.no_grad()
def sample(m,labels,seed=701,scale=2.,steps=32):
    m.eval();g=torch.Generator().manual_seed(seed);bar=schedule(m.cfg);ts=torch.linspace(999,0,steps).round().long().tolist()
    x=torch.randn((len(labels),3,m.cfg.resolution,m.cfg.resolution),generator=g)
    for i,t in enumerate(ts):
        a=bar[t];prev=bar[ts[i+1]] if i+1<len(ts) else x.new_tensor(1)
        ti=torch.full((len(x),),t)
        if scale==1:pred=m(x,ti,labels)
        else:
            u,c=m(torch.cat((x,x)),torch.cat((ti,ti)),torch.cat((torch.zeros_like(labels),labels))).chunk(2);pred=u+scale*(c-u)
        x0=pred.clamp(-1,1);eps=(x-a.sqrt()*x0)/(1-a).sqrt().clamp(min=1e-8);x=prev.sqrt()*x0+(1-prev).sqrt()*eps
    return x.clamp(-1,1)
SCENE_PROBES=[
 ("лес в Японии","Japanese forest"),("японский лес с сакурами","Japanese sakura forest"),
 ("нарисуй лес в Японии с цветущими сакурами на закате","Japanese sakura sunset *"),
 ("снежные горы днем","Snow mountains *"),("озеро в Японии с сакурами","Japan sakura lake *"),
 ("лес на закате","Sunset forest *"),("горы в Японии на закате","Japan mountains sunset"),
 ("озеро со снегом днем","Winter lake"),("нарисуй волшебный лес в Японии","Novel adjective"),
 ("космический корабль над Марсом","Unseen concept / no guarantee"),
 ("покажи рощу японских цветущих деревьев","Sakura paraphrase")]
def previews(m,old,out):
    rows=[];scene_rows=[]
    for seed in (701,702):
        for i,(prompt,label) in enumerate(PROMPTS):
            before=to_png(sample_x0(old,shape_tokens(prompt)[None],seed=seed,scale=2)[0]);after=to_png(sample(m,tokenize(prompt)[None],seed=seed)[0])
            p1=f"v3-shape-{seed}-{i+1:02d}.png";p2=f"v4-shape-{seed}-{i+1:02d}.png";before.save(out/p1);after.save(out/p2)
            rows.append(dict(prompt=prompt,label=label,heldout=i>=4,seed=seed,before=p1,after=p2,before_diagnostic=diagnostic(before,prompt),after_diagnostic=diagnostic(after.resize((32,32),Image.Resampling.NEAREST),prompt)))
        for i,(prompt,label) in enumerate(SCENE_PROBES):
            t=tokenize(prompt);s=time.monotonic();im=to_png(sample(m,t[None],seed=seed)[0]);filename=f"v4-scene-{seed}-{i+1:02d}.png";im.save(out/filename)
            scene_rows.append(dict(prompt=prompt,label=label,heldout="*" in label,token_count=int(t.ne(0).sum()),seed=seed,filename=filename,seconds=time.monotonic()-s))
    # Actual native outputs only. Comparison is enlargement, not new pixels or generation.
    font=ImageFont.truetype("DejaVuSans.ttf",14);title=ImageFont.truetype("DejaVuSans-Bold.ttf",20)
    g=Image.new("RGB",(780,800),(20,24,28));d=ImageDraw.Draw(g);d.text((12,8),"URIA V4 / NATIVE 64x64 RAW / SEED 701 / * HELD-OUT",font=title,fill=(235,240,240))
    for i,r in enumerate(scene_rows[:9]):
        x=i%3*260;y=i//3*250+42;d.text((x+9,y),r["label"],font=font,fill=(151,230,202));g.paste(Image.open(out/r["filename"]).resize((224,224),Image.Resampling.NEAREST),(x+18,y+20))
    g.save(out/"uria-v4-scenes.png")
    h=Image.new("RGB",(1040,850),(20,24,28));d=ImageDraw.Draw(h);d.text((12,8),"URIA V3 32px vs V4 64px / SHAPE RETENTION / SEED 701",font=title,fill=(235,240,240))
    for i,r in enumerate(rows[:8]):
        x=i%4*260;y=i//4*410+42;d.text((x+9,y),r["label"],font=font,fill=(151,230,202))
        for j,k in enumerate(("before","after")):d.text((x+5,y+30+j*185),("V3","V4")[j],font=font,fill=(220,220,220));h.paste(Image.open(out/r[k]).resize((176,176),Image.Resampling.NEAREST),(x+66,y+23+j*185))
    h.save(out/"uria-v4-shapes.png")
    return rows,scene_rows
def main():
    p=argparse.ArgumentParser();p.add_argument("--v3",required=True);p.add_argument("--out",required=True);p.add_argument("--steps",type=int,default=1800);p.add_argument("--threads",type=int,default=2);p.add_argument("--smoke",action="store_true");a=p.parse_args()
    assert 1<=a.steps<=1800 and 1<=a.threads<=4
    torch.set_num_threads(a.threads);torch.manual_seed(SEED);torch.use_deterministic_algorithms(True,warn_only=True)
    old,m=load(a.v3);start_hash=tensor_hash(m);start=time.monotonic();bar=schedule(CFG);g=torch.Generator().manual_seed(SEED)
    opt=torch.optim.AdamW(m.parameters(),lr=1.2e-4,foreach=False);logs=[];n=2 if a.smoke else a.steps
    for s in range(n):
        m.train();x,t,is_shape=batch(s);opt.zero_grad(set_to_none=True);l=loss(m,x,t,is_shape,bar,g);l.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step();logs.append(float(l.detach()))
        if (s+1)%100==0 or s+1==n:print("URIA_V4",s+1,n,"loss",sum(logs[-100:])/len(logs[-100:]),"sec",time.monotonic()-start,flush=True)
    train_seconds=time.monotonic()-start;assert tensor_hash(m)!=start_hash
    if a.smoke:
        t=tokenize("нарисуй японский лес с сакурами и неизвестным сюжетом");z=sample(m,t[None],steps=4);assert torch.isfinite(z).all() and z.shape==(1,3,64,64)
        print("V4_SMOKE",PARAMS,"native",list(z.shape),"free text tokens",int(t.ne(0).sum()),"shape replay",sum(batch(0)[2]).item(),"old unchanged",tensor_hash(old),flush=True);return
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False);del opt
    path=out/"uria-20m-v4-native64-fp16.pt";final_hash=tensor_hash(m)
    torch.save(dict(format="uria-pixel-ddpm-x0-v4-native64",model="Synthesis Uria V4 compact native64",origin="continued_verified_own_V3",config=asdict(CFG),weights={k:v.detach().cpu().half() for k,v in m.state_dict().items()},tokenizer=TOKENIZER,training_steps=n,previous_checkpoint_sha256=V3_SHA),path)
    m.load_state_dict(torch.load(path,weights_only=True,map_location="cpu")["weights"])
    shapes,scenes=previews(m,old,out)
    summary={}
    for k in ("before","after"):summary[k]=summarize([dict(heldout=x["heldout"],diagnostic=x[k+"_diagnostic"]) for x in shapes])
    report=dict(model="Uria V4 native 64x64 candidate",parameters=PARAMS,config=asdict(CFG),tokenizer=TOKENIZER,parent_checkpoint_sha256=V3_SHA,start_weights_sha=start_hash,trained_fp32_weights_sha=final_hash,saved_checkpoint_sha256=sha_file(path),reloaded_fp16_as_fp32_weights_sha=tensor_hash(m),checkpoint_bytes=path.stat().st_size,training_steps=n,batch=2,training_images_seen=n*2,scene_images_seen=n*2-(n*2+3)//4,shape_images_seen=(n*2+3)//4,training_seed=SEED,training_scene_combos=len(TRAIN),heldout_scene_combinations=sorted(HOLD),optimizer_state_saved=False,train_seconds=train_seconds,total_seconds=time.monotonic()-start,loss_first=logs[0],loss_last=logs[-1],shape_diagnostics=summary,shape_samples=shapes,scene_samples=scenes,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,limitations="Original synthetic illustrative scenes, free arbitrary prompt via learned hashed word/trigram embeddings; understanding limited to training concepts and synonyms, no guarantees for unseen concepts. Scenes judged by raw image inspection; shape heuristic compares downsampled native64 to old 32px. No automatic promotion.")
    (out/"report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print("URIA_V4_FINAL",json.dumps({k:v for k,v in report.items() if k not in ("shape_samples","scene_samples")},ensure_ascii=False),flush=True)
if __name__=="__main__":main()
