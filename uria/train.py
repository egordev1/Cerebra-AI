"""Bounded first 58M text-to-image pilot. Original procedural training data only."""
import argparse,hashlib,json,math,time,resource
from dataclasses import replace,asdict
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import torch
from uria import TARGET,Uria,schedule,noise_loss,sample
from shapes import batch,tokens,TRAIN,HOLDOUT,VOCAB

def tensor_hash(m):
    h=hashlib.sha256()
    for name,p in m.state_dict().items():h.update(name.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def file_sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def to_png(x):
    return Image.fromarray(((x.detach().cpu().permute(1,2,0).clamp(-1,1)+1)*127.5).round().to(torch.uint8).numpy(),"RGB")
PROMPTS=[
    ("красный круг слева","RED CIRCLE / LEFT"),
    ("зелёный квадрат справа","GREEN SQUARE / RIGHT"),
    ("синий треугольник поцентру","BLUE TRIANGLE / CENTER"),
    ("жёлтый круг справа","YELLOW CIRCLE / RIGHT"),
    ("красный треугольник справа","RED TRIANGLE / RIGHT *"),
    ("зелёный круг слева","GREEN CIRCLE / LEFT *"),
    ("синий квадрат поцентру","BLUE SQUARE / CENTER *"),
    ("жёлтый треугольник слева","YELLOW TRIANGLE / LEFT *"),
]
def gen_preview(model,folder,prefix,seed=701,steps=32):
    paths=[]
    for i,(prompt,_) in enumerate(PROMPTS):
        # Same seed across prompts, and same seed before and after training, isolates conditioning and training effects.
        img=to_png(sample(model,tokens(prompt)[None],steps=steps,seed=seed)[0])
        path=folder/f"{prefix}-{i+1:02d}.png";img.save(path);paths.append(path)
    return paths
def grid(before,after,folder):
    w=1000;cell=250;sz=160;h=2*370+52
    im=Image.new("RGB",(w,h),(20,24,28));d=ImageDraw.Draw(im)
    try:font=ImageFont.truetype("DejaVuSans.ttf",14);title=ImageFont.truetype("DejaVuSans-Bold.ttf",20)
    except OSError:font=title=ImageFont.load_default()
    d.text((14,11),"URIA 58M / RAW 32x32 GENERATED IMAGES  |  * HELD-OUT COMBINATION",font=title,fill=(235,240,240))
    for i,(_,label) in enumerate(PROMPTS):
        x=(i%4)*cell;y=(i//4)*370+48
        d.text((x+12,y+4),label,font=font,fill=(151,230,202))
        for j,(paths,caption) in enumerate(((before,"BEFORE"),(after,"AFTER"))):
            yy=y+27+j*173
            d.text((x+5,yy+5),caption,font=font,fill=(200,208,211))
            img=Image.open(paths[i]).convert("RGB").resize((sz,sz),Image.Resampling.NEAREST)
            im.paste(img,(x+75,yy))
    # Exact original samples are also available individually, not only enlarged grid.
    im.save(folder/"uria-first-pilot-grid.png")
def validation(model,cfg,split):
    model.eval();abar=schedule(cfg)
    losses=[]
    with torch.no_grad():
        for j in range(4):
            im,txt=batch(4,12345+j,split=split,size=cfg.resolution)
            gen=torch.Generator().manual_seed(76543+j)
            losses.append(float(noise_loss(model,im,txt,abar,generator=gen)))
    return sum(losses)/len(losses)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",required=True);parser.add_argument("--steps",type=int,default=1000)
    parser.add_argument("--batch",type=int,default=4);parser.add_argument("--threads",type=int,default=2)
    parser.add_argument("--seed",type=int,default=47);parser.add_argument("--sample-steps",type=int,default=32)
    a=parser.parse_args()
    if not 1<=a.steps<=1200 or not 1<=a.batch<=4 or not 1<=a.threads<=4 or not 2<=a.sample_steps<=64:raise ValueError("First pilot bounds")
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(a.seed);torch.set_num_threads(a.threads)
    torch.use_deterministic_algorithms(True,warn_only=True)
    # Spatial resolution does not change trainable parameter count.
    cfg=replace(TARGET,resolution=32);model=Uria(cfg);parameters=sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert parameters==58_579_683
    initial=tensor_hash(model);start=time.monotonic()
    v0=validation(model,cfg,"validation");h0=validation(model,cfg,"heldout")
    before=gen_preview(model,out,"untrained",steps=a.sample_steps)
    opt=torch.optim.AdamW(model.parameters(),lr=2e-4,foreach=False)
    abar=schedule(cfg);losses=[];training_start=time.monotonic()
    for step in range(a.steps):
        model.train()
        im,txt=batch(a.batch,a.seed+step,split="train",size=cfg.resolution)
        opt.zero_grad(set_to_none=True)
        loss=noise_loss(model,im,txt,abar);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
        losses.append(float(loss.detach()))
        if (step+1)%100==0 or step+1==a.steps:
            print("URIA STEP",step+1,"/",a.steps,"mean_recent_noise_MSE",round(sum(losses[-100:])/len(losses[-100:]),6),"seconds",round(time.monotonic()-training_start,1),flush=True)
    train_seconds=time.monotonic()-training_start
    final_fp32=tensor_hash(model);assert final_fp32!=initial
    v1=validation(model,cfg,"validation");h1=validation(model,cfg,"heldout")
    del opt
    # FP16 storage only. Reload and cast back to CPU float32; displayed final samples come from this exact saved checkpoint.
    checkpoint=out/"uria-58m-32px-pilot-fp16.pt"
    torch.save(dict(format="uria-pixel-ddpm-v1",model="Synthesis Uria",origin="random_initialization",config=asdict(cfg),
      weights={k:v.detach().cpu().half() for k,v in model.state_dict().items()},vocab=VOCAB,training_steps=a.steps),checkpoint)
    saved_sha=file_sha(checkpoint);saved=torch.load(checkpoint,map_location="cpu",weights_only=True)
    model.load_state_dict(saved["weights"]);model.eval()
    stored_as_fp32=tensor_hash(model)
    after=gen_preview(model,out,"trained",steps=a.sample_steps)
    grid(before,after,out)
    report=dict(model="Synthesis Uria 58M",origin="random_initialization",configuration=asdict(cfg),parameters=parameters,
      training_steps=a.steps,batch_size=a.batch,training_images_seen=a.steps*a.batch,source="original randomly varied geometric shapes; no external images or pretrained weights",
      train_combinations=len(TRAIN),heldout_combinations=[list(x) for x in sorted(HOLDOUT)],validation_sample_count=16,heldout_sample_count=16,
      initial_random_weights_sha=initial,trained_fp32_weights_sha=final_fp32,saved_checkpoint_sha256=saved_sha,
      reloaded_fp16_as_fp32_weights_sha=stored_as_fp32,checkpoint_bytes=checkpoint.stat().st_size,
      optimizer_state_saved=False,train_seconds=round(train_seconds,3),total_seconds=round(time.monotonic()-start,3),
      validation_noise_mse_before=v0,validation_noise_mse_after=v1,heldout_noise_mse_before=h0,heldout_noise_mse_after=h1,
      train_first_loss=losses[0],train_last_loss=losses[-1],seed=a.seed,preview_seed=701,preview_steps=a.sample_steps,
      samples=[dict(prompt=q,heldout=i>=4,untrained_filename=before[i].name,trained_filename=after[i].name) for i,(q,_) in enumerate(PROMPTS)],
      pytorch=torch.__version__,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
      readiness="First pixel diffusion pilot, simple shapes only; rough/noisy outputs possible. Not a general image generator. Inspect raw output.")
    (out/"report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("URIA FINAL",json.dumps(report,ensure_ascii=False),flush=True)
if __name__=="__main__":main()
