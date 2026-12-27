"""Bounded controlled Uria lesson: same model, visually curated prior data.
Control: 1000 pairs of updates from initial seed; continuation: 1000 pairs
from prior frozen weights with freshly initialized optimizers (not exact resume).
No network, no production changes, no private audit.
"""
import argparse,csv,hashlib,json,pathlib,re,shutil,time
MANIFEST_SHA="441d5763af7c8f5ff08ceb389cd021249964fcbb2a63bdbca3fc69a11d018e1e"
FILES={
 "G-frozen.pt":"4bc99f59d28df344e7ddf8513cc2d12b40e100d34a5bf8592b4a00e7a03cf8d4",
 "D-frozen.pt":"01a3263fde97fd17bd77e35373492ceaea97541922b7c866ceb8a062956d84bd",
 "training-report.json":"8c97549beef3cdad3d120115161b791f75679b92a76770f29ce78ae8a2cd063f",
 "LICENSE-CC-BY-4.0.txt":"419896aea50c15d6e40c5b4baf4bd346f78223b9a354c7357ad00262afdc08ec"}
def sha(b):return hashlib.sha256(b).hexdigest()
def validated_rows(prior,rejections):
    raw=(prior/'manifest.json').read_bytes()
    if sha(raw)!=MANIFEST_SHA:raise ValueError("prior manifest mismatch")
    m=json.loads(raw);rows=m['rows']
    known={r['id']:r for r in rows}
    if len(rows)!=144 or len(known)!=144:raise ValueError("unexpected original dataset")
    with rejections.open(newline='',encoding='utf-8') as f:bad=list(csv.DictReader(f))
    excluded={r['object_id'] for r in bad}
    if len(bad)!=31 or len(excluded)!=31 or not excluded<=known.keys():raise ValueError("invalid visual exclusion list")
    for x in bad:
        r=known[x['object_id']]
        if x['split']!=r['split'] or x['source_url']!=r['source_url']:raise ValueError("visual exclusion mismatch")
    for r in rows:
        if not re.fullmatch(r"[A-Z0-9]{10}",r['id']) or r['license']!="CC BY 4.0" or r['credit']!="Amazon.com":raise ValueError("license or identity mismatch")
        if sha((prior/'dataset'/(r['id']+'.png')).read_bytes())!=r['normalized_sha256']:raise ValueError("image content mismatch: "+r['id'])
    train=[r for r in rows if r['split']=='train' and r['id'] not in excluded]
    dev=[r for r in rows if r['split']=='dev' and r['id'] not in excluded]
    if (len(train),len(dev))!=(101,12):raise ValueError("clean split gate failed")
    if {r['group'] for r in train}&{r['group'] for r in dev}:raise ValueError("group leak")
    for f,h in FILES.items():
        if sha((prior/f).read_bytes())!=h:raise ValueError("original artifact file mismatch: "+f)
    return train,dev,excluded
def run(prior,rejections,out):
    import torch,numpy as np
    from PIL import Image,ImageOps,ImageDraw
    import gan_core as gan
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    train,dev,excluded=validated_rows(prior,rejections)
    out.mkdir(exist_ok=False,parents=True);(out/'dataset').mkdir()
    for f in ['LICENSE-CC-BY-4.0.txt','ATTRIBUTION.txt']:
        shutil.copyfile(prior/f,out/f)
    shutil.copyfile(rejections,out/'visual-rejections.csv')
    def load(r):
        with Image.open(prior/'dataset'/(r['id']+'.png')) as im:
            if im.size!=(128,128) or im.mode!='RGB':raise ValueError("unexpected normalized image")
            return im.copy()
    def tensor(r):
        return torch.from_numpy(np.array(load(r).resize((64,64),Image.Resampling.LANCZOS),dtype=np.float32)).permute(2,0,1)/255
    for r in train+dev:shutil.copyfile(prior/'dataset'/(r['id']+'.png'),out/'dataset'/(r['id']+'.png'))
    manifest=dict(source_run=52120549066,source_artifact=17980811727,source_manifest_sha256=MANIFEST_SHA,train=len(train),dev=len(dev),excluded=sorted(excluded),rows=train+dev,license_url="https://creativecommons.org/licenses/by/4.0/",credit="Amazon.com",method="visual review; original split preserved; no new photos")
    mb=json.dumps(manifest,indent=2,ensure_ascii=False).encode();(out/'manifest.json').write_bytes(mb);mh=sha(mb)
    pool=torch.stack([tensor(r) for r in train]);dev_pool=torch.stack([tensor(r) for r in dev])
    print("CLEAN_SOURCE_GATE_PASS",len(train),len(dev),len(excluded),mh,flush=True)
    original=json.loads((prior/'training-report.json').read_bytes())
    def th(m):
        h=hashlib.sha256()
        for k,x in sorted(m.state_dict().items()):
            h.update(k.encode());h.update(x.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    def dh(im):
        a=np.asarray(im.convert('L').resize((9,8),Image.Resampling.LANCZOS));return (a[:,1:]>a[:,:-1]).reshape(-1)
    original_train=[r for r in json.loads((prior/'manifest.json').read_bytes())['rows'] if r['split']=='train']
    ref=[dh(load(r).resize((64,64),Image.Resampling.LANCZOS)) for r in original_train]
    def sample(g,seeds,dest):
        result=[]
        for seed,x in zip(seeds,gan.sample(g,list(seeds))):
            im=Image.fromarray((x.detach().permute(1,2,0).clamp(0,1)*255).round().to(torch.uint8).numpy(),'RGB')
            im.save(dest/f'seed-{seed}.png');h=dh(im);mir=dh(ImageOps.mirror(im))
            dist=min(min(int(np.count_nonzero(h!=r)),int(np.count_nonzero(mir!=r))) for r in ref)
            result.append(dict(seed=seed,rgb_sha256=sha(im.tobytes()),nearest_original_train_dhash=dist,near_copy_flag=dist<=4))
        return result
    def fit(label,warm):
        dest=out/label;dest.mkdir()
        g,d=gan.models()
        if warm:
            for k,m in [('G',g),('D',d)]:
                checkpoint=torch.load(prior/f'{k}-frozen.pt',map_location='cpu',weights_only=True)
                if checkpoint['manifest_sha256']!=MANIFEST_SHA or checkpoint['steps']!=1000 or checkpoint['role']!=k or checkpoint['architecture']!='direct_rgb64_gan':raise ValueError("checkpoint metadata mismatch")
                m.load_state_dict(checkpoint['weights'],strict=True)
        initial={'G':th(g),'D':th(d)}
        expected=original['final_tensor_hashes' if warm else 'initial_hashes']
        if initial!=expected:raise ValueError("unexpected initial model tensors")
        go,do=gan.optimizers(g,d)
        logs=[];exposed=set();start=time.monotonic()
        for n in range(1000):
            sn=n+(1000 if warm else 0)
            rng=torch.Generator().manual_seed(9201+sn*100003)
            ix=torch.randint(0,len(pool),(4,),generator=rng).tolist();flips=(torch.rand(4,generator=rng)<.5).tolist()
            x=torch.stack([pool[i].flip(2) if flip else pool[i] for i,flip in zip(ix,flips)])
            lg=gan.step(g,d,go,do,x,sn);exposed.update(ix);logs.append(lg)
            if n==0 or (n+1)%100==0:print('CLEAN_TRAIN_STEP',label,n+1,lg,flush=True)
        g.eval().requires_grad_(False);d.eval().requires_grad_(False)
        final={'G':th(g),'D':th(d)}
        assert all(initial[k]!=final[k] for k in initial) and len(exposed)==len(train)
        with torch.inference_mode():dev_score=float(d(dev_pool).mean())
        for k,m in [('G',g),('D',d)]:
            torch.save(dict(weights=m.state_dict(),role=k,architecture='direct_rgb64_gan',steps=1000,prior_updates=1000 if warm else 0,manifest_sha256=mh),dest/f'{k}-frozen.pt')
        report=dict(label=label,warm_start=warm,optimizer_state_reset=warm,train_count=len(train),dev_count=len(dev),train_examples_exposed=len(exposed),G_updates=len(logs),D_updates=len(logs),aggregate_updates=2*len(logs),initial_hashes=initial,final_tensor_hashes=final,wall_seconds=time.monotonic()-start,dev_discriminator_mean_descriptive=dev_score,pilot=sample(g,gan.PILOT,dest),held=sample(g,gan.HELD,dest),loss_every_100=[dict(step=i+1,**x) for i,x in enumerate(logs) if i==0 or (i+1)%100==0])
        (dest/'report.json').write_text(json.dumps(report,indent=2))
        print('CLEAN_ARM_FINAL',json.dumps(report),flush=True);return report
    a=fit('clean-from-scratch',False)
    b=fit('clean-continuation',True)
    # Matched seed comparison, prior original output in top row; no scores invented.
    canvas=Image.new('RGB',(8*100,3*130),'#141b25');dr=ImageDraw.Draw(canvas)
    for j,(label,path) in enumerate([('prior',prior),('clean scratch',out/'clean-from-scratch'),('clean continuation',out/'clean-continuation')]):
        for i,seed in enumerate(gan.PILOT):
            with Image.open(path/f'seed-{seed}.png') as im:canvas.paste(im.resize((96,96),Image.Resampling.NEAREST),(i*100,j*130))
            dr.text((i*100,j*130+96),str(seed),fill='white')
        dr.text((0,j*130+110),label,fill='white')
    canvas.save(out/'comparison.png')
    sheet=Image.new('RGB',(8*100,2*120),'#141b25');dr=ImageDraw.Draw(sheet)
    for j,label in enumerate(['clean-from-scratch','clean-continuation']):
        for i,seed in enumerate(gan.HELD):
            with Image.open(out/label/f'seed-{seed}.png') as im:sheet.paste(im.resize((96,96),Image.Resampling.NEAREST),(i*100,j*120))
            dr.text((i*100,j*120+96),str(seed),fill='white')
        dr.text((0,j*120+108),label,fill='white')
    sheet.save(out/'held-comparison.png')
    final=dict(source_manifest_sha256=mh,G_updates=2000,D_updates=2000,aggregate_updates=4000,train_count=101,dev_count=12,excluded_count=31,new_photos=0,independent_visual_pending=True,deployed=False,arms=[a,b])
    (out/'training-report.json').write_text(json.dumps(final,indent=2));print('CLEAN_LESSON_FINAL',json.dumps({k:v for k,v in final.items() if k!='arms'}),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prior',type=pathlib.Path,required=True);p.add_argument('--rejections',type=pathlib.Path,required=True);p.add_argument('--out',type=pathlib.Path,required=True);a=p.parse_args();run(a.prior,a.rejections,a.out)
