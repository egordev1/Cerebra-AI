"""Original icon-like 64px object training supervision; never used for inference."""
import itertools,random
import numpy as np
from PIL import Image,ImageDraw
import torch
KINDS=("дерево","гора","дом","солнце","сакура")
POS=("слева","по центру","справа")
ALL=list(itertools.product(KINDS,POS))
HOLD={("дерево","справа"),("гора","слева"),("дом","справа"),("сакура","по центру")}
TRAIN=[c for c in ALL if c not in HOLD]
ALIASES={"дерево":["дерево","зелёное дерево","лиственное дерево","деревце"],"гора":["гора","высокая гора","горная вершина","скалистая гора"],"дом":["дом","домик","маленький дом","жилой дом"],"солнце":["солнце","солнышко","яркое солнце","солнечный диск"],"сакура":["сакура","розовая сакура","цветущая сакура","дерево сакуры"]}
def caption(combo,seed):
    kind,pos=combo;r=random.Random(seed);word=kind if r.random()<.70 else r.choice(ALIASES[kind])
    parts=[word,pos] if r.random()<.8 else [pos,word]
    if pos=="по центру" and r.random()<.35:parts=[word]
    return r.choice(["","нарисуй ","покажи ","иллюстрация ","рисунок "])+" ".join(parts)
def tint(rgb,r,k=10):return tuple(max(0,min(255,x+r.randint(-k,k))) for x in rgb)
def draw(combo,seed):
    kind,pos=combo;r=random.Random(seed)
    bg=tint((20,23,26),r,4);im=Image.new("RGB",(64,64),bg);d=ImageDraw.Draw(im)
    cx={"слева":17,"по центру":32,"справа":47}[pos]+r.randint(-1,1)
    cy=33+r.randint(-1,1);s=r.randint(12,13)
    if kind in ("дерево","сакура"):
        trunk=tint((160,89,44),r);d.rounded_rectangle((cx-3,cy-1,cx+3,cy+s+5),radius=1,fill=trunk)
        # Clear trunk plus single crown. Sakura is visibly pink instead of green.
        c=tint((237,119,164) if kind=="сакура" else (51,184,76),r)
        for ox,oy,rs in ((0,-8,8),(-7,-3,7),(7,-3,7),(0,0,8)):
            rr=max(5,rs+r.randint(-1,1));x=cx+ox;y=cy+oy-3
            d.ellipse((x-rr,y-rr,x+rr,y+rr),fill=tint(c,r,10))
        if kind=="сакура":
            for _ in range(7):
                x=cx+r.randint(-8,8);y=cy+r.randint(-10,1)
                d.ellipse((x-1,y-1,x+1,y+1),fill=tint((249,196,215),r,7))
    elif kind=="гора":
        top=cy-s;bottom=cy+s;c=tint((135,149,176),r)
        d.polygon([(cx,top),(cx-s,bottom),(cx+s,bottom)],fill=c)
        d.polygon([(cx,top),(cx-5,top+9),(cx,top+7),(cx+5,top+10)],fill=tint((237,239,244),r,5))
        d.polygon([(cx,top+7),(cx+5,top+10),(cx+s,bottom),(cx+2,bottom)],fill=tint((80,99,130),r))
    elif kind=="дом":
        b=cy+s;roof=cy-s;top=cy-2;w=s-2
        d.rectangle((cx-w,top,cx+w,b),fill=tint((210,159,101),r))
        d.polygon([(cx,roof),(cx-s-1,top),(cx+s+1,top)],fill=tint((183,65,58),r))
        d.rectangle((cx-3,b-9,cx+3,b),fill=tint((91,57,38),r))
        d.rectangle((cx-w+3,top+3,cx-w+7,top+7),fill=(255,235,146))
        d.rectangle((cx+w-7,top+3,cx+w-3,top+7),fill=(255,235,146))
    elif kind=="солнце":
        rad=s-4;c=tint((243,195,52),r)
        d.ellipse((cx-rad,cy-rad,cx+rad,cy+rad),fill=c)
        import math
        for j in range(8):
            a=math.pi*j/4
            d.line((round(cx+(rad+2)*math.cos(a)),round(cy+(rad+2)*math.sin(a)),round(cx+(rad+6)*math.cos(a)),round(cy+(rad+6)*math.sin(a))),fill=c,width=3)
    else:raise ValueError("training object")
    return torch.from_numpy(np.asarray(im,dtype=np.float32).copy()).permute(2,0,1)/127.5-1
