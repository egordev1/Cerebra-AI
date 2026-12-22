"""Google Quick Draw authentic labeled human sketches, CC BY 4.0.
Source: https://github.com/googlecreativelab/quickdraw-dataset
Data made available by Google, Inc. under CC BY 4.0:
https://creativecommons.org/licenses/by/4.0/
Modifications: select recognized drawings, rasterize vectors and normalize to 64x64.
No pretrained models, no synthetic object templates in this dataset.
"""
import argparse,urllib.request,urllib.parse,hashlib,json,random,io,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
CLASSES={"house":"дом","tree":"дерево","mountain":"гора","sun":"солнце","flower":"цветок","car":"машина"}
RANGE=524288
BASE="https://storage.googleapis.com/quickdraw_dataset/full/simplified/"
def get_raw(name):
    u=BASE+urllib.parse.quote(name)+".ndjson";q=urllib.request.Request(u,headers={"Range":f"bytes=0-{RANGE-1}","User-Agent":"CerebraAI-research/0.1 (https://github.com/egordev1/Cerebra-AI)"})
    with urllib.request.urlopen(q,timeout=45) as f:
        assert f.status==206 and f.headers.get("Content-Range","").startswith(f"bytes 0-{RANGE-1}/")
        raw=f.read(RANGE+1)
    assert len(raw)==RANGE
    return raw
def acquire(folder,expected=None):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);hashes={}
    from concurrent.futures import ThreadPoolExecutor
    def one(name):
        p=folder/(name+".ndjson");raw=p.read_bytes() if p.exists() else get_raw(name)
        digest=hashlib.sha256(raw).hexdigest()
        if expected:assert digest==expected[name],(name,digest,expected[name])
        if not p.exists():p.write_bytes(raw)
        print("QUICKDRAW",name,len(raw),digest,flush=True)
        return name,digest
    with ThreadPoolExecutor(max_workers=3) as ex:
        for name,digest in ex.map(one,CLASSES):hashes[name]=digest
    (folder/"source-hashes.json").write_text(json.dumps(hashes,indent=2)+"\n")
    return hashes
def records(folder):
    groups={};all_ids=set()
    for name in CLASSES:
        raw=(Path(folder)/(name+".ndjson")).read_bytes();rows=[]
        for line in raw.split(b"\n")[:-1]:
            try:
                x=json.loads(line)
                if x["word"]!=name or x["recognized"] is not True:continue
                key=str(x["key_id"]);strokes=x["drawing"]
                if key in all_ids or not strokes:continue
                if not all(len(s)==2 and len(s[0])==len(s[1]) and len(s[0])>=1 for s in strokes):continue
                all_ids.add(key);rows.append((key,strokes))
            except (ValueError,KeyError,TypeError):continue
        rows.sort(key=lambda r:hashlib.sha256(r[0].encode()).digest())
        n=len(rows);assert n>=350,(name,n)
        # Exact disjoint source IDs. Model never sees evaluator training or heldout image IDs.
        a=int(n*.55);b=int(n*.85)
        groups[name]={"generator":rows[:a],"judge_train":rows[a:b],"judge_test":rows[b:]}
    return groups
def raster(strokes,seed=None):
    # Rasterize authentic human vectors, not class-dependent rendering. Similar scale/line width for all classes.
    pts=[(x,y) for xs,ys in strokes for x,y in zip(xs,ys)]
    lo=np.min(pts,axis=0);hi=np.max(pts,axis=0);wh=hi-lo
    rng=random.Random(seed) if seed is not None else random.Random(0)
    scale=(105+rng.randint(-8,8) if seed is not None else 105)/max(1.,float(max(wh)))
    center=(lo+hi)/2;jx=rng.randint(-5,5) if seed is not None else 0;jy=rng.randint(-5,5) if seed is not None else 0
    im=Image.new("L",(128,128),255);d=ImageDraw.Draw(im);width=rng.randint(4,6) if seed is not None else 5
    for xs,ys in strokes:
        coords=[((x-center[0])*scale+64+jx,(y-center[1])*scale+64+jy) for x,y in zip(xs,ys)]
        if len(coords)>1:d.line(coords,fill=12,width=width,joint="curve")
        else:
            x,y=coords[0];d.ellipse((x-width/2,y-width/2,x+width/2,y+width/2),fill=12)
    return im.resize((64,64),Image.Resampling.LANCZOS).convert("RGB")
def caption(name,seed):
    r=random.Random(seed)
    gen={"house":"дома","tree":"дерева","mountain":"горы","sun":"солнца","flower":"цветка","car":"машины"}[name]
    word=CLASSES[name]
    return r.choice([f"чёрно-белый рисунок {gen}",f"рисунок {gen}",f"эскиз {gen}",f"набросок {gen}",f"{word} карандашом",f"нарисуй {word} чёрно-белым"])
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--expected");a=p.parse_args()
    expected=json.loads(Path(a.expected).read_text()) if a.expected else None
    h=acquire(a.out,expected);groups=records(a.out)
    print("SPLITS",{k:{s:len(v) for s,v in rows.items()} for k,rows in groups.items()},flush=True)
if __name__=="__main__":main()
