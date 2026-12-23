"""Actual native512 diffusion transfer, same Synthesis Uria parameter budget. Checkpointed training."""
import argparse, json, time, resource, random
from pathlib import Path
from dataclasses import replace,asdict
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from native128_v20 import CFG,PARAMS,relative_loss
from uria import Uria,schedule,sinusoid
from train import tensor_hash,to_png
from scene_v4 import TOKENIZER,tokenize
from shapes import TRAIN as SHAPE_TRAIN,draw as draw_shape
from objects_v6 import TRAIN,HOLD,caption as object_caption
from attention_v19 import native_shape_caption
from conditional_v2 import sha_file
from PIL import Image, ImageDraw, ImageFont
import numpy as np
CFG512=replace(CFG,resolution=512)
SEED=250721
class CheckpointedUria(Uria):
    """Same architecture and weights, exact residual recomputation, no new parameters."""
    def forward(self,x,t,tokens):
        assert x.ndim==4 and x.shape[-2:]==(self.cfg.resolution,)*2
        mask=tokens.ne(0).unsqueeze(-1)
        e=(self.embed(tokens)*mask).sum(dim=1)/mask.sum(dim=1).clamp(min=1)
        c=self.time(sinusoid(t,self.cfg.cond))+self.text(e)
        cp=lambda fn,*args:checkpoint(fn,*args,use_reentrant=False,preserve_rng_state=False) if self.training and torch.is_grad_enabled() else fn(*args)
        x=self.input(x);skips=[]
        for i,(r1,r2) in enumerate(self.down):
            x=cp(r1,x,c);skips.append(x);x=cp(r2,x,c);skips.append(x)
            if i<len(self.downsample): x=cp(self.downsample[i],x)
        x=cp(self.mid1,x,c);x=cp(self.attn,x);x=cp(self.mid2,x,c)
        for i,(r1,r2) in enumerate(self.up):
            x=cp(lambda xx,ss,cc,r=r1:r(torch.cat((xx,ss),dim=1),cc),x,skips.pop(),c)
            x=cp(lambda xx,ss,cc,r=r2:r(torch.cat((xx,ss),dim=1),cc),x,skips.pop(),c)
            if i<len(self.upsample):x=cp(lambda xx,r=self.upsample[i]:r(F.interpolate(xx,scale_factor=2,mode='nearest')),x)
        return cp(self.out,x)
def load(path,sha):
    assert sha_file(path)==sha
    c=torch.load(path,weights_only=True,map_location='cpu');assert c['config']==asdict(CFG) and c['tokenizer']==TOKENIZER
    m=Uria(CFG);m.load_state_dict(c['weights'],strict=True);assert sum(p.numel() for p in m.parameters())==PARAMS
    return m
def transfer(m):
    n=CheckpointedUria(CFG512);n.load_state_dict(m.state_dict(),strict=True)
    assert tensor_hash(m)==tensor_hash(n) and sum(x.numel() for x in n.parameters())==PARAMS
    return n
def shape_target(step):
    r=random.Random(SEED+step);c=sorted(SHAPE_TRAIN)[step%len(SHAPE_TRAIN)]
    seed=r.randrange(1<<50);return draw_shape(c,seed,512)[None],tokenize(native_shape_caption(c,seed,canonical=step%2==0))[None]
def object_target(step):
    # Draw vectors natively at 512; coordinate scale only, no raster upsample.
    r=random.Random(SEED+step);k,pos=sorted(TRAIN)[step%len(TRAIN)];assert (k,pos) not in HOLD
    x={'слева':128,'по центру':256,'справа':384}[pos]+r.randint(-8,8);y=256+r.randint(-12,12);s=r.randint(70,84)
    im=Image.new('RGB',(512,512),tuple(r.randint(16,30) for _ in range(3)));d=ImageDraw.Draw(im)
    if k in ('дерево','сакура'):
        d.rounded_rectangle((x-18,y-8,x+18,y+s+42),radius=8,fill=(157,90,46));col=(236,118,163) if k=='сакура' else (53,182,74)
        for ox,oy,rr in [(0,-45,49),(-40,-18,43),(40,-18,43),(0,2,47)]:d.ellipse((x+ox-rr,y+oy-rr,x+ox+rr,y+oy+rr),fill=col)
        if k=='сакура':
            for _ in range(12):
                xx=x+r.randint(-50,50);yy=y+r.randint(-64,-9);d.ellipse((xx-5,yy-5,xx+5,yy+5),fill=(250,197,218))
    elif k=='дом':
        d.rectangle((x-s+10,y-8,x+s-10,y+s),fill=(210,159,101));d.polygon([(x,y-s),(x-s-7,y-8),(x+s+7,y-8)],fill=(183,65,58))
        d.rectangle((x-18,y+s-55,x+18,y+s),fill=(91,57,38))
        for side in (-1,1):d.rectangle((x+side*35-11,y+9,x+side*35+11,y+32),fill=(255,235,146))
    elif k=='гора':
        d.polygon([(x,y-s),(x-s,y+s),(x+s,y+s)],fill=(135,149,176));d.polygon([(x,y-s),(x-29,y-s+55),(x,y-s+43),(x+31,y-s+62)],fill=(237,239,244));d.polygon([(x,y-s+43),(x+31,y-s+62),(x+s,y+s),(x+15,y+s)],fill=(80,99,130))
    else:
        import math
        rr=s-23;d.ellipse((x-rr,y-rr,x+rr,y+rr),fill=(243,195,52))
        for i in range(8):
            a=i*math.pi/4;d.line((round(x+(rr+10)*math.cos(a)),round(y+(rr+10)*math.sin(a)),round(x+(rr+35)*math.cos(a)),round(y+(rr+35)*math.sin(a))),fill=(243,195,52),width=16)
    return torch.from_numpy(np.asarray(im,dtype=np.float32).copy()).permute(2,0,1)[None]/127.5-1,tokenize(object_caption((k,pos),SEED+step))[None]
def loss(m,teacher,img,labels,g,step):
    # Native target plus global pooled supervision. Coarse mentor sees native128 pooled target
    # with standardized noise; this is a training auxiliary, not image upscaling in inference.
    bar=schedule(CFG512);t=torch.randint(600,1000,(1,),generator=g) if step%3 else torch.randint(0,600,(1,),generator=g)
    a=bar[t,None,None,None];noise=torch.randn(img.shape,generator=g);z=a.sqrt()*img+(1-a).sqrt()*noise
    if step%13==12: labels=torch.zeros_like(labels)
    pred=m(z,t,labels);pix=relative_loss(pred,img)
    q=F.avg_pool2d(pred,4);target=F.avg_pool2d(img,4)
    with torch.no_grad():ref=teacher(a.sqrt()*target+(1-a).sqrt()*4*F.avg_pool2d(noise,4),t,labels)
    coarse=F.l1_loss(q,target)+.35*F.l1_loss(q,ref)
    # Balance global spatial occupancy, strongly discourage many disconnected islands.
    occ=torch.sigmoid((pred.max(1,keepdim=True).values+.4)*8);mask=(img.max(1,keepdim=True).values>-.4).float()
    global_occ=F.l1_loss(F.avg_pool2d(occ,32),F.avg_pool2d(mask,32))
    projection=F.l1_loss(occ.mean(2),mask.mean(2))+F.l1_loss(occ.mean(3),mask.mean(3))
    return pix+1.4*coarse+2*global_occ+projection,dict(coarse=float(coarse.detach()),global_occ=float(global_occ.detach()))
@torch.inference_mode()
def sample(m,prompt,seed,steps):
    m.eval();labels=tokenize(prompt)[None];g=torch.Generator().manual_seed(seed);bar=schedule(m.cfg);ts=torch.linspace(999,0,steps).round().long().tolist()
    x=torch.randn((1,3,m.cfg.resolution,m.cfg.resolution),generator=g)
    for i,t in enumerate(ts):
        a=bar[t];prev=bar[ts[i+1]] if i+1<len(ts) else x.new_tensor(1);ti=torch.full((1,),t)
        u=m(x,ti,torch.zeros_like(labels));c=m(x,ti,labels);x0=(u+2*(c-u)).clamp(-1,1);eps=(x-a.sqrt()*x0)/(1-a).sqrt().clamp(min=1e-8);x=prev.sqrt()*x0+(1-prev).sqrt()*eps
    assert torch.isfinite(x).all()
    return x.clamp(-1,1)
def smoke(a):
    p=load(a.parent,a.sha).eval().requires_grad_(False);m=transfer(p)
    torch.manual_seed(SEED);g=torch.Generator().manual_seed(SEED)
    # Exact math parity of checkpointed forward at 128 (no random model).
    z=torch.randn(1,3,128,128,generator=g);t=torch.tensor([881]);lab=tokenize('красный квадрат слева')[None]
    test=CheckpointedUria(CFG);test.load_state_dict(p.state_dict(),strict=True);test.train()
    with torch.no_grad(): assert torch.equal(p(z,t,lab),test(z,t,lab))
    del test,z
    opt=torch.optim.AdamW(m.parameters(),lr=3e-5,foreach=False)
    before_hash=tensor_hash(m)
    for i,fn in enumerate((shape_target,object_target)):
        img,lab=fn(i);assert img.shape==(1,3,512,512);m.train();start=time.monotonic();opt.zero_grad(set_to_none=True);l,stats=loss(m,p,img,lab,g,i);l.backward()
        gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);assert gn>0;opt.step();print('SMOKE512_STEP',i+1,'loss',float(l.detach()),'grad',float(gn),'seconds',time.monotonic()-start,'peak_mib',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,stats,flush=True)
    assert before_hash!=tensor_hash(m)
    start=time.monotonic();im=to_png(sample(m,'зелёный квадрат справа',250999,4)[0]);assert im.size==(512,512);im.save(Path(a.out)/'smoke-native512.png');print('SMOKE512_OK',PARAMS,'actual native',im.size,'sample_seconds',time.monotonic()-start,'peak_mib',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,flush=True)
# Independent dev combinations (training-permitted concepts, distinct seeds, no fixed test samples).
DEV=[("жёлтый квадрат слева",2501701,"shape"),("дом по центру",2501702,"object")]
# Fixed tests include novel location/wording; never consulted for checkpoint selection.
FINAL=[("красный треугольник справа",2502731,"shape"),("зелёный круг слева",2502732,"shape"),("дерево справа",2502733,"object")]
def fragmentation(im):
    # On a 128 proxy mask use 4-connectivity, count islands >.1% image. Report separately from class.
    a=np.asarray(im.resize((128,128),Image.Resampling.BOX),dtype=np.float32)/255
    v=a.max(2);mask=v>max(.18,float(np.percentile(v,30))+.45*(float(np.percentile(v,95))-float(np.percentile(v,30))))
    seen=np.zeros(mask.shape,bool);sizes=[]
    for y,x in zip(*np.where(mask)):
        if seen[y,x]:continue
        stack=[(y,x)];seen[y,x]=True;n=0
        while stack:
            yy,xx=stack.pop();n+=1
            for dy,dx in ((1,0),(-1,0),(0,1),(0,-1)):
                ry,rx=yy+dy,xx+dx
                if 0<=ry<128 and 0<=rx<128 and mask[ry,rx] and not seen[ry,rx]:seen[ry,rx]=True;stack.append((ry,rx))
        sizes.append(n)
    total=int(mask.sum());large=sum(v>=16 for v in sizes)
    return dict(foreground_fraction=total/16384,components_ge_16=large,largest_fraction=max(sizes,default=0)/max(1,total))
def diagnose(im,prompt,kind):
    from conditional_v2 import diagnostic
    from native128_v20 import diagnostic_object
    f=fragmentation(im)
    if kind=="shape":
        q=diagnostic(im.resize((32,32),Image.Resampling.NEAREST),prompt);ok=all(q.get(k,False) for k in ('shape_ok','color_ok','position_ok'))
    else:
        k,pos=prompt.split(" ",1);q=diagnostic_object(im.resize((64,64),Image.Resampling.BOX),(k,pos));ok=bool(q["kind_ok"] and q["position_ok"])
    coherent=f["components_ge_16"]<=2 and f["largest_fraction"]>=.75 and .025<=f["foreground_fraction"]<=.30
    return dict(proxy=q,fragmentation=f,strict_proxy=ok,coherent=coherent,score=2*int(ok)+int(coherent))
def evaluate(m,probes,out,prefix,steps):
    rows=[]
    for i,(prompt,seed,kind) in enumerate(probes):
        t=time.monotonic();im=to_png(sample(m,prompt,seed,steps)[0]);assert im.size==(m.cfg.resolution,)*2
        fn=f"{prefix}-{i:02}.png";im.save(out/fn)
        r=dict(prompt=prompt,seed=seed,kind=kind,steps=steps,resolution=m.cfg.resolution,filename=fn,seconds=time.monotonic()-t,**diagnose(im,prompt,kind));rows.append(r);print("URIA_V25_SAMPLE",json.dumps(r,ensure_ascii=False),flush=True)
    return dict(score=sum(r["score"] for r in rows),n=len(rows),rows=rows)
def save(m,path,step,parent_sha):
    torch.save(dict(format="uria-pixel-ddpm-x0-v25-native512",model="Synthesis Uria V25 experimental native512",config=asdict(CFG512),tokenizer=TOKENIZER,weights={k:v.detach().cpu().half() for k,v in m.state_dict().items()},text_pooling="mean",training_steps=step,parent_sha256=parent_sha),path)
def training(a):
    out=Path(a.out);parent_start=time.monotonic();p=load(a.parent,a.sha).eval().requires_grad_(False);m=transfer(p)
    # Optional alternate: compare on the same untouched native512 dev, not final probes.
    base=evaluate(m,DEV,out,"dev-parent-primary",8);selection=[dict(parent_sha=a.sha,**base)]
    if a.alternate:
        alt=load(a.alternate,a.alternate_sha).eval().requires_grad_(False);altm=transfer(alt);d=evaluate(altm,DEV,out,"dev-parent-alternate",8);selection.append(dict(parent_sha=a.alternate_sha,**d))
        if d["score"]>base["score"]:
            p,m,base,a.sha=alt,altm,d,a.alternate_sha
        else:del alt,altm
    start_hash=tensor_hash(m);g=torch.Generator().manual_seed(SEED);opt=torch.optim.AdamW(m.parameters(),lr=3e-5,foreach=False)
    wall=time.monotonic();parent_selection_seconds=wall-parent_start;train_sec=0;count=0;best_score=-1;best_step=0;dev=[dict(step=0,**base)];losses=[];counts={"shape":0,"object":0}
    for i in range(a.steps):
        if i and (train_sec>=a.train_seconds or time.monotonic()-wall>=2700):break
        # First 60% emphasized shapes for global area/location; 40% balanced object replay.
        shape=i%5 in (0,1,3);img,labels=(shape_target if shape else object_target)(i)
        m.train();t=time.monotonic();opt.zero_grad(set_to_none=True);l,stats=loss(m,p,img,labels,g,i);l.backward();gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
        train_sec+=time.monotonic()-t;count=i+1;counts["shape" if shape else "object"]+=1;losses.append(float(l.detach()))
        print("URIA_V25",count,a.steps,"loss",losses[-1],"optimizer_loop_sec",train_sec,"gradient",float(gn),"peak_mib",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,flush=True)
        # Real intermediate backup, then dev. At worst final remains available.
        if count%40==0:
            save(m,out/"uria-v25-interim-fp16.pt",count,a.sha)
            d=evaluate(m,DEV,out,f"dev-{count}",8);dev.append(dict(step=count,**d))
            if d["score"]>best_score:best_score=d["score"];best_step=count;save(m,out/"uria-v25-best-fp16.pt",count,a.sha)
    assert count and tensor_hash(m)!=start_hash
    final=out/"uria-v25-final-fp16.pt";save(m,final,count,a.sha)
    # One final dev measurement if no recent measurement; save before evaluate.
    if dev[-1]["step"]!=count:
        d=evaluate(m,DEV,out,f"dev-{count}",8);dev.append(dict(step=count,**d))
        if d["score"]>best_score:best_score=d["score"];best_step=count;save(m,out/"uria-v25-best-fp16.pt",count,a.sha)
    best=out/"uria-v25-best-fp16.pt";assert best.is_file()
    r=dict(model="Synthesis Uria V25 Experimental native512",parameters=PARAMS,training_steps=count,train_seconds=train_sec,train_and_dev_wall_seconds=time.monotonic()-wall,parent_selection_seconds=parent_selection_seconds,counts=counts,parent_checkpoint_sha256=a.sha,parent_selection=selection,development=dev,selected_dev_step=best_step,initial_dev_score=base["score"],selected_dev_score=best_score,selected_eligible=best_score>base["score"],saved_checkpoint_sha256=sha_file(best),final_checkpoint_sha256=sha_file(final),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,limitations="Direct native512 targets; selection only separate DEV seeds; same model size; RGB/geometry and fragmentation proxies, no deployment.")
    (out/"training-complete.json").write_text(json.dumps(r,ensure_ascii=False,indent=2));print("URIA_V25_TRAIN_COMPLETE",json.dumps({k:v for k,v in r.items() if k not in ("parent_selection","development")},ensure_ascii=False),flush=True)
def final_eval(a):
    out=Path(a.out);r=json.load(open(out/"training-complete.json"));path=a.parent if r["parent_checkpoint_sha256"]==a.sha else a.alternate
    p=load(path,r["parent_checkpoint_sha256"]).eval();baseline=transfer(p).eval();m=Uria(CFG512)
    best=out/"uria-v25-best-fp16.pt";assert sha_file(best)==r["saved_checkpoint_sha256"];m.load_state_dict(torch.load(best,map_location="cpu",weights_only=True)["weights"],strict=True)
    t=time.monotonic();rows={}
    # Distinct direct-noise images at identical seeds and same number of DDIM steps.
    for label,model in (("baseline128",p),("baseline512",baseline),("trained512",m)):
        rows[label]=evaluate(model,FINAL,out,label,16)
    r.update(evaluation_seconds=time.monotonic()-t,total_seconds=r["train_and_dev_wall_seconds"]+r.get("parent_selection_seconds",0)+time.monotonic()-t,fixed=rows)
    (out/"report.json").write_text(json.dumps(r,ensure_ascii=False,indent=2))
    print("URIA_V25_FINAL",json.dumps({k:v for k,v in r.items() if k not in ("parent_selection","development")},ensure_ascii=False),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--parent',required=True);p.add_argument('--sha',required=True);p.add_argument('--alternate');p.add_argument('--alternate-sha');p.add_argument('--out',required=True);p.add_argument('--threads',type=int,default=4);p.add_argument('--smoke',action='store_true');p.add_argument('--train-only',action='store_true');p.add_argument('--evaluate-only',action='store_true');p.add_argument('--steps',type=int,default=120);p.add_argument('--train-seconds',type=int,default=2100);a=p.parse_args();torch.set_num_threads(a.threads);Path(a.out).mkdir(parents=True,exist_ok=True)
    assert 1<=a.threads<=4 and 1<=a.steps<=120 and 1<=a.train_seconds<=2100 and sum((a.smoke,a.train_only,a.evaluate_only))==1
    assert bool(a.alternate)==bool(a.alternate_sha)
    if a.smoke:smoke(a)
    elif a.train_only:training(a)
    else:final_eval(a)
if __name__=='__main__':main()
