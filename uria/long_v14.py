"""Synthesis Uria V14 — Experimental Image Generation. One bounded resumable CPU segment.
Own model only. Real Fashion-MNIST MIT images and own icon/shape data.
Exact FP32 model/optimizer/EMA/RNG checkpoint; all snapshots small FP16 inference candidates.
No inference serving, no deployment, no external pretrained models.
"""
import argparse,hashlib,json,math,os,random,resource,shutil,time
from pathlib import Path
from dataclasses import asdict
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import torch
from torch.nn import functional as F
from uria import Uria,schedule
from native64 import CFG,PARAMS,sample
from scene_v4 import TOKENIZER,tokenize
from fashion_data import read,acquire,image as photo_image,SHA as DATA_SHA
from fashion_v13 import replay_batch,loss,diagnostic_object
from conditional_v2 import sha_file,diagnostic,summarize
from train import tensor_hash,to_png,PROMPTS
from objects_v6 import KINDS,POS,HOLD
SEED=1414731
V8_SHA="01906019d9fd31cccce89d496926383379ad5e9b3474f582d35c255992ebfab4"
V12_SHA="896939d042296f84edee7cf9d6a6415ca8ebdb6c1075a53dccc52a474541a3cd"
V13_SHA="a032cf8553683de8001662dd0371421b585165148024568131fcd471102e7bf0"
CLASSES=["футболка","брюки","свитер","платье","пальто","сандалия","рубашка","кроссовок","сумка","ботинок"]
GEN=["футболки","брюк","свитера","платья","пальто","сандалии","рубашки","кроссовка","сумки","ботинка"]
FRESH=["серая фотография футболочки","изображение пары длинных штанов в оттенках серого","монохромный снимок тёплого свитера","предметное изображение женского платья","покажи серое пальто на тёмном фоне","чёрно-белый снимок открытой сандалии","фото рубашки без цвета","серая фотография спортивного кроссовка","предметный снимок дамской сумочки","монохромное изображение ботинка"]
MAX_WALL=48*3600
STAGE_BUDGET=4*3600+15*60
RESERVE=25*60
EMA_DECAY=.9995
VERSION="uria-v14-long-state-v1"
def data_splits(folder):
    x,y=read(folder,"train");xt,yt=read(folder,"t10k");assert len(x)==60000 and len(xt)==10000
    groups={}
    for k in range(10):
        ids=np.flatnonzero(y==k);g=np.random.default_rng(130045+k);g.shuffle(ids)
        testids=np.flatnonzero(yt==k);g.shuffle(testids)
        groups[k]={"generator":ids[:4000].tolist(),"judge_train":ids[4000:5500].tolist(),"judge_test":testids[:250].tolist()}
        assert not set(groups[k]["generator"])&set(groups[k]["judge_train"])
    return x,y,xt,yt,groups
def caption(k,seed,canonical=False):
    a=CLASSES[k];g=GEN[k];r=random.Random(seed)
    if canonical:return "чёрно-белый снимок "+g
    return r.choice(["чёрно-белый снимок "+g,"серое предметное фото "+g,"предметный снимок "+g,"покажи "+a+" на чёрном фоне","изображение "+g+" в оттенках серого","снимок "+g+" на тёмном фоне"])
def batch(step,data):
    cyc,slot=divmod(step,10)
    # 50% authentic photo, 20% shape, 20% object and 10% original scene rehearsal.
    if slot not in (1,3,5,7,9):
        mapped={0:0,2:4,4:1,6:2,8:9}[slot]
        return replay_batch(cyc*10+mapped)
    ix=cyc*5+(1,3,5,7,9).index(slot);x,_,_,_,groups=data;xs=[];labels=[];wrong=[];cls=[]
    paired=(ix//10+ix)%5==0
    k=ix%10
    for j in range(2):
        idx=(ix//10)*2+(0 if paired else j)
        # Deterministic shuffled epochs with no dependence on process lifetime.
        epoch,pos=divmod(idx,len(groups[k]["generator"]));order=groups[k]["generator"]
        # Coprime affine index permutation (4000 values; 1597 coprime to 4000).
        rid=order[(pos*1597+epoch*907+k*127)%len(order)]
        seed=(SEED<<24)+idx*10+k+900000000;im=photo_image(x[rid],seed)
        xs.append(torch.from_numpy(np.asarray(im,dtype=np.float32).copy()).permute(2,0,1)/127.5-1)
        labels.append(tokenize(caption(k,seed+j,canonical=j==0)));wrong.append(tokenize(caption((k+1)%10,seed+j,canonical=j==0)));cls.append(-2-k)
    return torch.stack(xs),torch.stack(labels),torch.stack(wrong),["photo"]*2,torch.tensor(cls),torch.full((2,),-1),torch.full((2,),-1),torch.stack(labels),torch.stack(labels),0,paired
def load_model(path,sha,allowed):
    assert sha_file(path)==sha,("checkpoint hash",path)
    ck=torch.load(path,map_location="cpu",weights_only=True)
    assert ck["format"] in allowed and ck["config"]==asdict(CFG) and ck["tokenizer"]==TOKENIZER
    m=Uria(CFG);m.load_state_dict(ck["weights"],strict=True)
    assert sum(p.numel() for p in m.parameters())==PARAMS
    return m
def frozen(path,sha,formats):
    m=load_model(path,sha,formats);m.eval();m.requires_grad_(False);return m
def heads_new():
    return torch.nn.ModuleList([torch.nn.Linear(96,8),torch.nn.Linear(96,3),torch.nn.Linear(96,4),torch.nn.Linear(192,10)])
def judge_new():
    return torch.nn.Sequential(torch.nn.Conv2d(1,16,5,padding=2),torch.nn.ReLU(),torch.nn.MaxPool2d(2),torch.nn.Conv2d(16,32,3,padding=1),torch.nn.ReLU(),torch.nn.MaxPool2d(2),torch.nn.Conv2d(32,48,3,padding=1),torch.nn.ReLU(),torch.nn.MaxPool2d(2),torch.nn.Flatten(),torch.nn.Linear(48*4*4,10))
def train_judge(data,smoke=False):
    torch.manual_seed(SEED+42);x,y,xt,yt,groups=data
    def get(split,array):
        xs=[];ys=[]
        for k in range(10):
            ids=groups[k][split][:12] if smoke else groups[k][split]
            for i in ids:
                a=np.asarray(photo_image(array[i]).convert("L"),dtype=np.float32)/255;xs.append(a);ys.append(k)
        xx=torch.from_numpy(np.stack(xs))[:,None];return F.interpolate(xx,size=(32,32),mode="bilinear",align_corners=False),torch.tensor(ys)
    xx,yy=get("judge_train",x);vv,vy=get("judge_test",xt)
    net=judge_new();opt=torch.optim.AdamW(net.parameters(),lr=.002)
    for _ in range(1 if smoke else 6):
        net.train()
        for ids in torch.randperm(len(xx)).split(128):
            opt.zero_grad(set_to_none=True);l=F.cross_entropy(net(xx[ids]),yy[ids]);l.backward();opt.step()
    net.eval();net.requires_grad_(False)
    with torch.no_grad():acc=float((net(vv).argmax(1)==vy).float().mean())
    return net,dict(train_count=len(xx),official_test_count=len(vv),heldout_accuracy=acc,method="scratch CNN on disjoint authentic image IDs; evaluation only, not optimized by Uria")
def seed_all():
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
def pack_rng(g):
    ns=np.random.get_state()
    return dict(python=random.getstate(),numpy=(ns[0],ns[1].tolist(),int(ns[2]),int(ns[3]),float(ns[4])),torch=torch.get_rng_state(),generator=g.get_state())
def unpack_rng(r,g):
    random.setstate(r["python"]);n=r["numpy"];np.random.set_state((n[0],np.array(n[1],dtype=np.uint32),n[2],n[3],n[4]));torch.set_rng_state(r["torch"]);g.set_state(r["generator"])
def stable_state_hash(d):
    h=hashlib.sha256()
    for k,v in sorted(d.items()):
        h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def save_exact(folder,m,heads,opt,ema,g,judge,judge_info,step,stage,deadline,parent_sha,counts,loss_sum):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    ck=dict(format=VERSION,model=m.state_dict(),heads=heads.state_dict(),optimizer=opt.state_dict(),ema=ema,rng=pack_rng(g),judge=judge.state_dict(),judge_info=judge_info,step=step,stage=stage,deadline=deadline,parent_checkpoint_sha256=parent_sha,anchor_sha256=V8_SHA,mentor_sha256=V12_SHA,config=asdict(CFG),tokenizer=TOKENIZER,data_sha=DATA_SHA,counts=counts,loss_sum=loss_sum,ema_decay=EMA_DECAY)
    tmp=folder/"state.tmp.pt";path=folder/"state.pt";torch.save(ck,tmp);os.replace(tmp,path)
    manifest=dict(format=VERSION,sha256=sha_file(path),bytes=path.stat().st_size,step=step,stage=stage,deadline=deadline,parent_checkpoint_sha256=parent_sha,model_sha256=tensor_hash(m),ema_sha256=stable_state_hash(ema))
    p=folder/"state.tmp.json";p.write_text(json.dumps(manifest,indent=2)+"\n");os.replace(p,folder/"state.json")
    return manifest
def load_exact(folder,expected_stage,deadline,parent_sha):
    folder=Path(folder);manifest=json.loads((folder/"state.json").read_text());path=folder/"state.pt"
    assert manifest["format"]==VERSION and manifest["sha256"]==sha_file(path) and manifest["bytes"]==path.stat().st_size
    ck=torch.load(path,map_location="cpu",weights_only=True)
    assert ck["format"]==VERSION and ck["stage"]==expected_stage and ck["deadline"]==deadline and ck["parent_checkpoint_sha256"]==parent_sha and ck["config"]==asdict(CFG) and ck["data_sha"]==DATA_SHA and ck["ema_decay"]==EMA_DECAY
    assert ck["step"]==manifest["step"] and ck["stage"]==manifest["stage"]
    m=Uria(CFG);m.load_state_dict(ck["model"],strict=True);heads=heads_new();heads.load_state_dict(ck["heads"])
    opt=torch.optim.AdamW(list(m.parameters())+list(heads.parameters()),lr=7e-5,foreach=False);opt.load_state_dict(ck["optimizer"])
    ema=ck["ema"];assert tensor_hash(m)==manifest["model_sha256"] and stable_state_hash(ema)==manifest["ema_sha256"]
    judge=judge_new();judge.load_state_dict(ck["judge"]);judge.eval();judge.requires_grad_(False)
    g=torch.Generator();unpack_rng(ck["rng"],g)
    return m,heads,opt,ema,g,judge,ck["judge_info"],ck["step"],ck["counts"],ck["loss_sum"]
def new_state(parent,parent_sha,data,smoke=False):
    seed_all();judge,info=train_judge(data,smoke);seed_all()
    m=load_model(parent,parent_sha,("uria-pixel-ddpm-x0-v8-native64","uria-pixel-ddpm-x0-v12-native64","uria-pixel-ddpm-x0-v13-native64"))
    if parent_sha==V13_SHA:assert tensor_hash(m)=="319b19b5b96002cb9f576866403dfb761d905c7b1a6a2766384c26c4e91fc7aa"
    heads=heads_new();opt=torch.optim.AdamW(list(m.parameters())+list(heads.parameters()),lr=7e-5,foreach=False)
    ema={k:v.detach().clone() for k,v in m.state_dict().items()};g=torch.Generator().manual_seed(SEED+99)
    return m,heads,opt,ema,g,judge,info,0,dict(shape=0,object=0,scene=0,photo=0),0.
def run_step(m,heads,opt,ema,g,mentor,anchor,data,step):
    m.train();x,t,w,kinds,cl,po,co,sc,sp,shift,paired=batch(step,data)
    # Step-based schedule, independent of interruptions/job boundaries.
    frac=min(1.,step/160000);lr=1.5e-5+(7e-5-1.5e-5)*(.5+.5*math.cos(math.pi*frac))
    for group in opt.param_groups:group["lr"]=lr
    opt.zero_grad(set_to_none=True);l,rank,aux,equiv,teacher=loss(m,heads,mentor,anchor,x,t,w,kinds,cl,po,co,sc,sp,shift,paired,bar,g,step)
    # V13 retained photos but regressed old object recognition. On every old-object replay
    # step, explicitly preserve own V8's canonical conditioning with a separate same-noise target.
    if kinds[0]=="object":
        ts=torch.randint(150,1000,(1,),generator=g);e=torch.randn(x[:1].shape,generator=g)
        aa=bar[ts,None,None,None];noisy=aa.sqrt()*x[:1]+(1-aa).sqrt()*e
        with torch.no_grad():target=anchor(noisy,ts,t[:1])
        l=l+.35*F.mse_loss(m(noisy,ts,t[:1]),target)
    if not torch.isfinite(l):raise RuntimeError("nonfinite training loss")
    l.backward();torch.nn.utils.clip_grad_norm_(list(m.parameters())+list(heads.parameters()),1,error_if_nonfinite=True);opt.step()
    with torch.no_grad():
        for k,v in m.state_dict().items():ema[k].mul_(EMA_DECAY).add_(v.detach(),alpha=1-EMA_DECAY)
    return float(l.detach()),kinds
def photo_proxy(judge,im,k):
    a=np.asarray(im,dtype=np.float32)/255;gray=a.mean(2);chroma=float((a.max(2)-a.min(2)).mean());fg=float((gray>.18).mean());border=np.concatenate([gray[:5].ravel(),gray[-5:].ravel(),gray[:,:5].ravel(),gray[:,-5:].ravel()]);bg=float(border.mean())
    x=F.interpolate(torch.from_numpy(gray)[None,None],size=(32,32),mode="bilinear",align_corners=False)
    with torch.no_grad():p=judge(x).softmax(1)[0];j=int(p.argmax())
    style=chroma<.10 and .06<=fg<=.75 and bg<.22
    return dict(predicted=CLASSES[j],expected=CLASSES[k],confidence=float(p.max()),style_ok=style,correct=style and j==k,foreground_fraction=fg,border_brightness=bg,chroma=chroma)
def gallery(rows,out,name,title,n=24):
    rows=rows[:n];w=1200;h=((len(rows)+5)//6)*226+45;g=Image.new("RGB",(w,h),(20,24,28));d=ImageDraw.Draw(g);font=ImageFont.truetype("DejaVuSans.ttf",15);bold=ImageFont.truetype("DejaVuSans-Bold.ttf",21);d.text((12,8),title,font=bold,fill=(235,240,240))
    for i,r in enumerate(rows):
        x=i%6*200;y=i//6*226+40;d.text((x+7,y),r["label"][:24],font=font,fill=(151,230,202));g.paste(Image.open(out/r["filename"]).resize((176,176),Image.Resampling.NEAREST),(x+12,y+25));d.text((x+8,y+204),"seed "+str(r["seed"]),font=font,fill=(204,217,217))
    g.save(out/name)
def evaluate(ema,judge,data,out,stage,deadline):
    # EMA actual generation. No renderer or source lookup in the inference path.
    m=Uria(CFG);m.load_state_dict(ema,strict=True);m.eval();rows=[];shapes=[];objects=[];unknown=[]
    for seed,mode in ((701,"fixed"),(702,"fixed"),(1000+stage,"fresh")):
        for k in range(10):
            if time.time()>deadline-180:raise TimeoutError("deadline reserve exhausted during evaluation")
            prompt=caption(k,7,True) if mode=="fixed" else FRESH[k]
            im=to_png(sample(m,tokenize(prompt)[None],seed=seed)[0]);f=f"photo-{mode}-{seed}-{k}.png";im.save(out/f)
            rows.append(dict(prompt=prompt,label=CLASSES[k],filename=f,seed=seed,mode=mode,diagnostic=photo_proxy(judge,im,k)))
    for seed in (701,702):
        for i,(prompt,label) in enumerate(PROMPTS):
            if time.time()>deadline-180:raise TimeoutError("deadline reserve exhausted during shapes")
            im=to_png(sample(m,tokenize(prompt)[None],seed=seed)[0]);f=f"shape-{seed}-{i+1:02d}.png";im.save(out/f)
            shapes.append(dict(prompt=prompt,label=label,filename=f,seed=seed,heldout=i>=4,diagnostic=diagnostic(im.resize((32,32),Image.Resampling.NEAREST),prompt)))
    for k in KINDS:
        for pos in POS:
            if time.time()>deadline-180:raise TimeoutError("deadline reserve exhausted during objects")
            prompt=k+" "+pos;im=to_png(sample(m,tokenize(prompt)[None],seed=701)[0]);f=f"object-{len(objects):02d}.png";im.save(out/f)
            objects.append(dict(prompt=prompt,label=prompt,filename=f,seed=701,heldout=(k,pos) in HOLD,diagnostic=diagnostic_object(im,(k,pos))))
    for prompt in ("зонт с ручкой","кошка сидит слева","пандусы на марсианском вокзале","японский лес с сакурами"):
        if time.time()>deadline-180:raise TimeoutError("deadline reserve exhausted during OOV")
        im=to_png(sample(m,tokenize(prompt)[None],seed=1000+stage)[0]);f=f"unknown-{len(unknown):02d}.png";im.save(out/f);unknown.append(dict(prompt=prompt,label=prompt,filename=f,seed=1000+stage))
    gallery(rows,out,"photos.png","URIA V14 / ACTUAL GENERATED 64px / EMA / fixed and fresh prompts",30)
    gallery(shapes,out,"shapes.png","URIA V14 / ACTUAL GENERATED SHAPES / EMA",16)
    gallery(objects,out,"objects.png","URIA V14 / ACTUAL GENERATED OBJECTS / EMA",15)
    gallery(unknown,out,"unknown.png","URIA V14 / UNKNOWN OR COMPLEX REQUESTS / EMA",4)
    photo_summary={mode:dict(count=sum(r["mode"]==mode for r in rows),style_ok=sum(r["mode"]==mode and r["diagnostic"]["style_ok"] for r in rows),style_and_class=sum(r["mode"]==mode and r["diagnostic"]["correct"] for r in rows)) for mode in ("fixed","fresh")}
    obj_summary={"count":len(objects),"kind_position":sum(r["diagnostic"]["kind_ok"] and r["diagnostic"]["position_ok"] for r in objects),"heldout_count":sum(r["heldout"] for r in objects),"heldout_both":sum(r["heldout"] and r["diagnostic"]["kind_ok"] and r["diagnostic"]["position_ok"] for r in objects)}
    return dict(photo_diagnostics=photo_summary,shape_diagnostics=summarize(shapes),object_template_diagnostics=obj_summary,photo_samples=rows,shape_samples=shapes,object_samples=objects,unknown_samples=unknown)
def snapshot(folder,ema,stage,step,parent_sha):
    d=Path(folder)/"snapshots";d.mkdir(exist_ok=True);p=d/f"uria-v14-stage-{stage:02d}-ema-fp16.pt"
    torch.save(dict(format="uria-pixel-ddpm-x0-v14-native64",model="Synthesis Uria V14 Experimental Image Generation",origin="continued_verified_own_model",config=asdict(CFG),tokenizer=TOKENIZER,weights={k:v.detach().cpu().half() for k,v in ema.items()},training_steps=step,stage=stage,previous_checkpoint_sha256=parent_sha),p)
    q=dict(filename=p.name,sha256=sha_file(p),bytes=p.stat().st_size,stage=stage,steps=step,ema=True);(d/(p.stem+".json")).write_text(json.dumps(q,indent=2)+"\n")
    return q
def main():
    p=argparse.ArgumentParser();p.add_argument("--parent");p.add_argument("--parent-sha",required=True);p.add_argument("--anchor");p.add_argument("--mentor");p.add_argument("--fashion",required=True);p.add_argument("--state",required=True);p.add_argument("--out",required=True);p.add_argument("--stage",type=int,required=True);p.add_argument("--deadline",type=int,required=True);p.add_argument("--seconds",type=int,default=STAGE_BUDGET);p.add_argument("--smoke",action="store_true");a=p.parse_args()
    assert 1<=a.stage<=12 and 1<=a.seconds<=STAGE_BUDGET
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True,warn_only=True)
    global bar;bar=schedule(CFG)
    data=data_splits(a.fashion);folder=Path(a.state);folder.mkdir(parents=True,exist_ok=True);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    fr=folder/"frozen";fr.mkdir(exist_ok=True)
    if a.stage==1:
        assert a.parent and a.anchor and a.mentor and not (folder/"state.pt").exists()
        shutil.copyfile(a.anchor,fr/"anchor.pt");shutil.copyfile(a.mentor,fr/"mentor.pt")
        state=new_state(a.parent,a.parent_sha,data,a.smoke)
    else:state=load_exact(folder,a.stage-1,a.deadline,a.parent_sha)
    m,heads,opt,ema,g,judge,judge_info,step,counts,loss_sum=state
    anchor=frozen(fr/"anchor.pt",V8_SHA,("uria-pixel-ddpm-x0-v8-native64",));mentor=frozen(fr/"mentor.pt",V12_SHA,("uria-pixel-ddpm-x0-v12-native64",))
    # Frozen model construction consumes torch RNG; restore actual saved training RNG for exact continuation.
    if a.stage>1:
        ck=torch.load(folder/"state.pt",map_location="cpu",weights_only=True);unpack_rng(ck["rng"],g);del ck
    started=time.monotonic();startstep=step
    stop=min(time.time()+a.seconds,a.deadline-RESERVE)
    if a.smoke:
        # Exact continuation mechanics test with uninterrupted and reload branch.
        l,k=run_step(m,heads,opt,ema,g,mentor,anchor,data,step);step+=1;loss_sum+=l
        for t in k:counts[t]+=1
        save_exact(folder,m,heads,opt,ema,g,judge,judge_info,step,a.stage,a.deadline,a.parent_sha,counts,loss_sum)
        l1,_=run_step(m,heads,opt,ema,g,mentor,anchor,data,step);h1=tensor_hash(m);e1=stable_state_hash(ema)
        m2,h2,opt2,e2,g2,_,_,step2,_,_=load_exact(folder,a.stage,a.deadline,a.parent_sha)
        l2,_=run_step(m2,h2,opt2,e2,g2,mentor,anchor,data,step2)
        assert h1==tensor_hash(m2) and e1==stable_state_hash(e2) and l1==l2
        # Compare full optimizer states, including Adam moments and step counters.
        d1=opt.state_dict();d2=opt2.state_dict();assert d1["param_groups"]==d2["param_groups"]
        for k in d1["state"]:
            for name,v in d1["state"][k].items():
                if torch.is_tensor(v):assert torch.equal(v,d2["state"][k][name])
                else:assert v==d2["state"][k][name]
        # Test canonical old-object anchor path explicitly after the exact comparison.
        val,kinds=run_step(m2,h2,opt2,e2,g2,mentor,anchor,data,4);assert kinds==["object","object"] and math.isfinite(val)
        print("EXACT_RESUME_SMOKE",dict(step=step2,loss=l2,model_sha=h1,ema_sha=e1,optimizer_exact=True,rng_restored=True,object_anchor_smoke_loss=val),flush=True);return
    if stop<=time.time():raise TimeoutError("no safe training window before global deadline")
    recent=[]
    while time.time()<stop:
        val,kinds=run_step(m,heads,opt,ema,g,mentor,anchor,data,step);step+=1;loss_sum+=val;recent.append(val)
        for k in kinds:counts[k]+=1
        if step%250==0:print("URIA_V14",a.stage,"step",step,"mean_recent",sum(recent[-250:])/len(recent[-250:]),"wall",time.time(),flush=True)
    assert step>startstep
    train_elapsed=time.monotonic()-started
    manifest=save_exact(folder,m,heads,opt,ema,g,judge,judge_info,step,a.stage,a.deadline,a.parent_sha,counts,loss_sum)
    snap=snapshot(folder,ema,a.stage,step,a.parent_sha)
    # Actual sample inference draws from the saved EMA state. Preserve training RNG around evaluation.
    rng=pack_rng(g)
    eval_failed=False
    try:evaluation=evaluate(ema,judge,data,out,a.stage,a.deadline)
    except TimeoutError as e:
        evaluation=dict(evaluation_incomplete=str(e),partial_actual_images=sorted(p.name for p in out.glob("*.png")));eval_failed=True
    unpack_rng(rng,g)
    more=(not eval_failed and a.stage<12 and time.time()+RESERVE+20*60<a.deadline)
    report=dict(model="Synthesis Uria V14 — Experimental Image Generation",candidate_only=True,parameters=PARAMS,stage=a.stage,global_steps=step,segment_steps=step-startstep,global_sample_exposures=step*2,counts=counts,segment_train_seconds=train_elapsed,segment_train_and_eval_seconds=time.monotonic()-started,deadline_epoch=a.deadline,parent_sha256=a.parent_sha,anchor_sha256=V8_SHA,mentor_sha256=V12_SHA,exact_state=manifest,ema_snapshot=snap,mean_training_loss=loss_sum/step,independent_judge=judge_info,data_source="Fashion-MNIST MIT Copyright 2017 Zalando SE, original 28px grayscale product photos resized for native64; no pretrained model",data_sha256=DATA_SHA,continue_chain=more,limitations="Generated-domain judge and object template metrics are proxies, visual inspection required. No promotion or serving.",**evaluation)
    (out/"report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n");shutil.copyfile(folder/"state.json",out/"state-manifest.json")
    if not more:shutil.copyfile(folder/"snapshots"/snap["filename"],out/"uria-v14-final-ema-fp16.pt")
    if os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"],"a") as f:f.write(f"done={'false' if more else 'true'}\nstate_sha={manifest['sha256']}\nstep={step}\ndeadline={a.deadline}\n")
    print("URIA_V14_SEGMENT",json.dumps({k:v for k,v in report.items() if not k.endswith("samples")},ensure_ascii=False),flush=True)
if __name__=="__main__":main()
