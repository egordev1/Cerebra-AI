"""Same-checkpoint comparison: reviewed old pool versus old + 40 fresh chairs."""
import argparse,hashlib,json,pathlib,re,shutil,time,random
import numpy as np
from PIL import Image,ImageOps,ImageDraw
ORIGINAL_SHA='441d5763af7c8f5ff08ceb389cd021249964fcbb2a63bdbca3fc69a11d018e1e'
CLEAN_SHA='3812d0127e3bc95115d15a1351a14858f520c9fc6b25f8379246843da37d4b5f'
CAND_SHA='3a368ef72d6ef7b2848a07ce4ffbfdbda4067176aae7f07646e6f51dcafc3294'
REVIEW_SHA='a2d51bfb45bf99a67f6e21da0c82bcb9d2aa55a611d075f66315cccc1f0d4cf1'
WEIGHTS={'G':'1be1efd84bc16b938c49ac72d9c704c433a5755c0cf7940c254ab9d431b7c2e5','D':'454c9ab08462027a516b34625183a6dfd86680bc79d9eab94bfc5ae3fe29683f'}
TENSORS={'G':'cb44ba8a6366ff5045ef42d7b859547a479479b396e9085d9a7f621d94fd3f6d','D':'18e82604ac57ef821c29b5544a31eae46dd602a67d0a72fd109df6d57494df08'}
LICENSE_SHA='419896aea50c15d6e40c5b4baf4bd346f78223b9a354c7357ad00262afdc08ec'
def sha(b):return hashlib.sha256(b).hexdigest()
def check(p,h):
    b=p.read_bytes()
    if sha(b)!=h:raise ValueError('digest mismatch: '+str(p))
    return b
def dh(im):
    a=np.asarray(im.convert('L').resize((9,8),Image.Resampling.LANCZOS));return (a[:,1:]>a[:,:-1]).reshape(-1)
def fingerprints(p):
    with Image.open(p) as im:
        if im.mode!='RGB' or im.size!=(128,128):raise ValueError('unexpected image geometry')
        return [dh(im),dh(ImageOps.mirror(im))]
def data_rows(folder,h,n):
    check(folder/'LICENSE-CC-BY-4.0.txt',LICENSE_SHA)
    m=json.loads(check(folder/'manifest.json',h));rows=m['rows']
    if len(rows)!=n:raise ValueError('manifest size')
    for key in ['id','group','image_id','raw_sha256','normalized_sha256']:
        if len({r[key] for r in rows})!=n:raise ValueError('duplicate '+key)
    for r in rows:
        if not re.fullmatch('[A-Z0-9]{10}',r['id']) or r['license']!='CC BY 4.0' or r['credit']!='Amazon.com':raise ValueError('identity or license')
        check(folder/'dataset'/(r['id']+'.png'),r['normalized_sha256'])
    return rows
def validate(original,clean,cand,review_path):
    original_rows=data_rows(original,ORIGINAL_SHA,144);clean_rows=data_rows(clean,CLEAN_SHA,113);candidates=data_rows(cand,CAND_SHA,64)
    old={r['id']:r for r in original_rows}
    for r in clean_rows:
        if old.get(r['id'])!=r:raise ValueError('original split or row changed')
    # Verify all prior and all candidate identities, including rejected items.
    for key in ['id','group','image_id','raw_sha256','normalized_sha256']:
        if {r[key] for r in original_rows}&{r[key] for r in candidates}:raise ValueError('candidate duplicates original '+key)
    for k,h in WEIGHTS.items():check(clean/'clean-continuation'/f'{k}-frozen.pt',h)
    review=json.loads(check(review_path,REVIEW_SHA))
    if review['candidate_manifest_sha256']!=CAND_SHA or len(review['rows'])!=64:raise ValueError('review metadata')
    decision={r['id']:r for r in review['rows']}
    if len(decision)!=64 or set(decision)!={r['id'] for r in candidates}:raise ValueError('review coverage')
    accepted=[]
    for r in candidates:
        x=decision[r['id']]
        for k in ['normalized_sha256','raw_sha256','group','image_id']:
            if x[k]!=r[k]:raise ValueError('review hash/identity discrepancy')
        if x['decision']=='accepted':accepted.append(dict(r,split='train'))
        elif x['decision']!='rejected':raise ValueError('bad decision')
    train=[r for r in clean_rows if r['split']=='train'];dev=[r for r in clean_rows if r['split']=='dev']
    if (len(train),len(dev),len(accepted))!=(101,12,40):raise ValueError('fixed dataset split')
    ph=[]
    for r in original_rows:ph.extend(fingerprints(original/'dataset'/(r['id']+'.png')))
    for r in accepted:
        curr=fingerprints(cand/'dataset'/(r['id']+'.png'))
        if any(np.count_nonzero(h!=p)<=4 for h in curr for p in ph):raise ValueError('visual duplicate hash gate')
        ph.extend(curr)
    return train,dev,accepted
def run(original,clean,cand,review_path,out):
    import torch
    import gan_core as gan
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    train,dev,new=validate(original,clean,cand,review_path)
    out.mkdir(exist_ok=False,parents=True);(out/'dataset').mkdir()
    def path(r):
        return (cand if r['id'] in new_ids else clean)/'dataset'/(r['id']+'.png')
    new_ids={r['id'] for r in new}
    def load(r):
        with Image.open(path(r)) as im:return im.copy()
    def tensor(r):
        return torch.from_numpy(np.array(load(r).resize((64,64),Image.Resampling.LANCZOS),dtype=np.float32)).permute(2,0,1)/255
    for r in train+dev+new:shutil.copyfile(path(r),out/'dataset'/(r['id']+'.png'))
    for f in ['LICENSE-CC-BY-4.0.txt','ATTRIBUTION.txt']:shutil.copyfile(cand/f,out/f)
    shutil.copyfile(review_path,out/'visual-review.json')
    manifest=dict(source_clean_run=52134457535,source_candidate_run=52267502824,original_sha256=ORIGINAL_SHA,clean_sha256=CLEAN_SHA,candidate_sha256=CAND_SHA,review_sha256=REVIEW_SHA,old_train=101,dev=12,new_train=40,credit='Amazon.com',license_url='https://creativecommons.org/licenses/by/4.0/',rows=train+dev+new)
    mb=json.dumps(manifest,indent=2,ensure_ascii=False).encode();(out/'manifest.json').write_bytes(mb);mh=sha(mb)
    print('EXPANSION_GATE_PASS',101,12,40,mh,flush=True)
    dev_pool=torch.stack([tensor(r) for r in dev])
    # Hash reference includes all original images and all accepted new train photos.
    # This is only a near-copy warning, not quality metric.
    ref=[]
    for r in json.loads((original/'manifest.json').read_bytes())['rows']:
        with Image.open(original/'dataset'/(r['id']+'.png')) as im:ref.append(dh(im.resize((64,64),Image.Resampling.LANCZOS)))
    ref.extend(dh(load(r).resize((64,64),Image.Resampling.LANCZOS)) for r in new)
    def th(m):
        h=hashlib.sha256()
        for k,x in sorted(m.state_dict().items()):h.update(k.encode());h.update(x.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    # Identical initialization, optimizer reset and seed schedule for both arms.
    def fit(label,rows):
        dest=out/label;dest.mkdir()
        pool=torch.stack([tensor(r) for r in rows])
        g,d=gan.models()
        for k,m in [('G',g),('D',d)]:
            ck=torch.load(clean/'clean-continuation'/f'{k}-frozen.pt',map_location='cpu',weights_only=True)
            if ck['manifest_sha256']!=CLEAN_SHA or ck['steps']!=1000 or ck['prior_updates']!=1000 or ck['role']!=k or ck['architecture']!='direct_rgb64_gan':raise ValueError('checkpoint metadata')
            m.load_state_dict(ck['weights'],strict=True)
        initial={'G':th(g),'D':th(d)}
        if initial!=TENSORS:raise ValueError('starting tensor mismatch')
        go,do=gan.optimizers(g,d)
        seen=set();logs=[];start=time.monotonic()
        for n in range(1000):
            sn=n+2000
            rng=torch.Generator().manual_seed(9201+sn*100003)
            ix=torch.randint(0,len(pool),(4,),generator=rng).tolist();flips=(torch.rand(4,generator=rng)<.5).tolist()
            batch=torch.stack([pool[i].flip(2) if flip else pool[i] for i,flip in zip(ix,flips)])
            lg=gan.step(g,d,go,do,batch,sn);seen.update(ix);logs.append(lg)
            if n==0 or (n+1)%100==0:print('EXPANSION_STEP',label,n+1,lg,flush=True)
        g.eval().requires_grad_(False);d.eval().requires_grad_(False)
        final={'G':th(g),'D':th(d)}
        assert all(initial[k]!=final[k] for k in initial) and len(seen)==len(rows)
        with torch.inference_mode():score=float(d(dev_pool).mean())
        for k,m in [('G',g),('D',d)]:
            torch.save(dict(weights=m.state_dict(),role=k,architecture='direct_rgb64_gan',steps=1000,prior_updates=2000,manifest_sha256=mh,arm=label),dest/f'{k}-frozen.pt')
        samples=[]
        for panel,seeds in [('matched',gan.PILOT),('fresh',tuple(range(31841,31849)))]:
            for seed,x in zip(seeds,gan.sample(g,list(seeds))):
                im=Image.fromarray((x.detach().permute(1,2,0).clamp(0,1)*255).round().to(torch.uint8).numpy(),'RGB')
                im.save(dest/f'seed-{seed}.png');h=dh(im);mir=dh(ImageOps.mirror(im))
                distance=min(min(int(np.count_nonzero(h!=p)),int(np.count_nonzero(mir!=p))) for p in ref)
                samples.append(dict(seed=seed,panel=panel,rgb_sha256=sha(im.tobytes()),nearest_train_or_original_dhash=distance,near_copy_flag=distance<=4))
        rep=dict(label=label,train_count=len(rows),new_train_count=len(rows)-101,dev_count=12,exposed=len(seen),new_exposed=sum(rows[i]['id'] in new_ids for i in seen),G_updates=1000,D_updates=1000,aggregate_updates=2000,initial_hashes=initial,final_tensor_hashes=final,optimizer_state_reset=True,step_seed_offset=2000,wall_seconds=time.monotonic()-start,dev_discriminator_mean_descriptive=score,samples=samples,loss_every_100=[dict(step=i+1,**x) for i,x in enumerate(logs) if i==0 or (i+1)%100==0])
        (dest/'report.json').write_text(json.dumps(rep,indent=2));print('EXPANSION_ARM_FINAL',json.dumps(rep),flush=True);return rep
    a=fit('old-only',train);b=fit('old-plus-fresh',train+new)
    blind=['old-only','old-plus-fresh'];random.SystemRandom().shuffle(blind)
    for label,seeds in [('matched',gan.PILOT),('fresh',tuple(range(31841,31849)))]:
        sheet=Image.new('RGB',(8*140,2*160),'#141b25');d=ImageDraw.Draw(sheet)
        for j,arm in enumerate(blind):
            for i,seed in enumerate(seeds):
                with Image.open(out/arm/f'seed-{seed}.png') as im:sheet.paste(im.resize((128,128),Image.Resampling.NEAREST),(i*140,j*160))
                d.text((i*140,j*160+128),str(seed),fill='white')
            d.text((0,j*160+143),'A' if j==0 else 'B',fill='white')
        sheet.save(out/f'blind-{label}.png')
    (out/'blind-key.json').write_text(json.dumps({'A':blind[0],'B':blind[1]}))
    final=dict(matched=8,fresh=8,train_control=101,train_expanded=141,dev=12,new_photos=40,G_updates=2000,D_updates=2000,aggregate_updates=4000,manifest_sha256=mh,independent_visual_pending=True,deployed=False,arms=[a,b])
    (out/'training-report.json').write_text(json.dumps(final,indent=2));print('EXPANSION_FINAL',json.dumps({k:v for k,v in final.items() if k!='arms'}),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['original','clean','candidates','review','out']:p.add_argument('--'+name,type=pathlib.Path,required=True)
    a=p.parse_args();run(a.original,a.clean,a.candidates,a.review,a.out)
