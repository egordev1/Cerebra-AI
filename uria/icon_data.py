"""Authentic licensed artist-designed icon sources; not photographs, not pretrained.
Twemoji graphics CC BY 4.0, Copyright Twitter, Inc. and contributors.
Noto Emoji SVGs Apache 2.0, Copyright 2013 Google Inc.
Microsoft Fluent Emoji MIT, copyright Microsoft, source-disjoint evaluation only.
All source bytes SHA256 verified; modifications are rasterization, scale/translation.
"""
import argparse,urllib.request,urllib.parse,json,hashlib,io,random
from pathlib import Path
from PIL import Image,ImageOps
import numpy as np
CLASSES={
"дом":(["1f3e0","1f3e1"],"House","house"),
"дерево":(["1f332","1f333"],"Deciduous tree","deciduous_tree"),
"гора":(["26f0","1f3d4"],"Mountain","mountain"),
"солнце":(["2600","1f31e"],"Sun","sun"),
"машина":(["1f697","1f698"],"Automobile","automobile"),
"зонт":(["2602","2614"],"Umbrella","umbrella"),
"яблоко":(["1f34e","1f34f"],"Red apple","red_apple"),
"книга":(["1f4d5","1f4d7","1f4d8","1f4d9"],"Closed book","closed_book"),
"цветок":(["1f33c","1f338","1f33b"],"Blossom","blossom")}
UA="CerebraAI-research/0.1 (https://github.com/egordev1/Cerebra-AI)"
def sources():
    rows=[]
    for label,(codes,folder,slug) in CLASSES.items():
        for code in codes:
            rows.append(dict(label=label,source="twemoji",split="train",asset=code,ext="png",url=f"https://raw.githubusercontent.com/twitter/twemoji/v14.0.2/assets/72x72/{code}.png",license="CC BY 4.0",author="Twitter Inc. and contributors"))
            rows.append(dict(label=label,source="noto",split="train",asset=code,ext="svg",url=f"https://fonts.gstatic.com/s/e/notoemoji/latest/{code}/emoji.svg",license="Apache 2.0",author="Google Inc."))
        rows.append(dict(label=label,source="fluent",split="heldout",asset=slug,ext="svg",url="https://raw.githubusercontent.com/microsoft/fluentui-emoji/main/assets/"+urllib.parse.quote(folder)+f"/Color/{slug}_color.svg",license="MIT",author="Microsoft Corporation"))
    return rows
def rawget(url):
    q=urllib.request.Request(url,headers={"User-Agent":UA})
    with urllib.request.urlopen(q,timeout=30) as f:return f.read(2*1024*1024)
def raster(raw,ext):
    if ext=="svg":
        import cairosvg
        raw=cairosvg.svg2png(bytestring=raw,output_width=128,output_height=128,unsafe=False)
    im=Image.open(io.BytesIO(raw)).convert("RGBA");box=im.getchannel("A").getbbox();assert box
    return im.crop(box)
def acquire(folder,expected=None):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    from concurrent.futures import ThreadPoolExecutor
    rows=sources() if expected is None else expected
    def one(row):
        row=dict(row);stem=row["source"]+"-"+row["asset"];p=folder/(stem+"."+row["ext"])
        try:
            raw=p.read_bytes() if p.exists() else rawget(row["url"])
            h=hashlib.sha256(raw).hexdigest()
            if "sha256" in row:assert h==row["sha256"]
            im=raster(raw,row["ext"]);assert min(im.size)>10
            if not p.exists():p.write_bytes(raw)
            im.save(folder/(stem+".rgba.png"));row.update(sha256=h,file=stem+".rgba.png",size=list(im.size));return row
        except Exception as e:
            if expected is not None:raise
            print("SKIP",stem,type(e).__name__,str(e)[:80],flush=True);return None
    with ThreadPoolExecutor(max_workers=8) as ex:ok=[x for x in ex.map(one,rows) if x]
    groups={k:{s:[x for x in ok if x["label"]==k and x["split"]==s] for s in ("train","heldout")} for k in CLASSES}
    for k,g in groups.items():print(k,"train",len(g["train"]),"heldout",len(g["heldout"]),flush=True)
    assert all(len(g["train"])>=2 and len(g["heldout"])>=1 for g in groups.values()),"Insufficient source-disjoint icons"
    assert all(len(set(x["source"] for x in g["train"]))>=2 for g in groups.values()),"Require both independent training artist sources"
    (folder/"manifest.json").write_text(json.dumps(ok,indent=2,ensure_ascii=False)+"\n")
    return groups
def load_groups(folder):
    folder=Path(folder);rows=json.loads((folder/"manifest.json").read_text())
    return {k:{s:[(x,Image.open(folder/x["file"]).convert("RGBA")) for x in rows if x["label"]==k and x["split"]==s] for s in ("train","heldout")} for k in CLASSES}
POS=("слева","по центру","справа")
HOLD={"дом":"справа","дерево":"справа","гора":"слева","солнце":"по центру","машина":"справа","зонт":"по центру","яблоко":"слева","книга":"справа","цветок":"по центру"}
GEN={"дом":"дома","дерево":"дерева","гора":"горы","солнце":"солнца","машина":"машины","зонт":"зонта","яблоко":"яблока","книга":"книги","цветок":"цветка"}
def image(im,pos,seed=None):
    rng=random.Random(seed if seed is not None else 0);n=rng.randint(26,35) if seed is not None else 32
    obj=im.copy();obj.thumbnail((n,n),Image.Resampling.LANCZOS)
    cx={"слева":17,"по центру":32,"справа":47}[pos]+(rng.randint(-1,1) if seed is not None else 0);cy=32+(rng.randint(-2,2) if seed is not None else 0)
    out=Image.new("RGBA",(64,64),(18,20,23,255));out.alpha_composite(obj,(cx-obj.width//2,cy-obj.height//2));return out.convert("RGB")
def caption(k,pos,seed,canonical=False):
    r=random.Random(seed);p={"слева":["слева","в левой части"],"по центру":["по центру","в центре"],"справа":["справа","в правой части"]}[pos];q=pos if canonical else r.choice(p)
    if canonical:return "цветная иконка "+GEN[k]+" "+q
    return r.choice(["цветная иконка "+GEN[k]+" "+q,"значок "+GEN[k]+" "+q,"нарисуй иконку "+GEN[k]+" "+q,"иллюстрация: "+k+" "+q,"покажи цветной значок "+GEN[k]+" "+q])
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--expected");a=p.parse_args()
    expected=json.loads(Path(a.expected).read_text()) if a.expected else None;acquire(a.out,expected)
if __name__=="__main__":main()
