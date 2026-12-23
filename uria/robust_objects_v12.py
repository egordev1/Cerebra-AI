"""Original icon variations + natural Russian captions for training only."""
import random
from objects_v6 import KINDS,POS,TRAIN,HOLD
from PIL import Image,ImageDraw
import torch,numpy as np,math
GEN={"дерево":"дерева","гора":"горы","дом":"дома","солнце":"солнца","сакура":"сакуры"}
ALIASES={"дерево":["дерево","зелёное дерево","лиственное дерево","деревце"],"гора":["гора","снежная гора","горная вершина","высокая гора"],"дом":["дом","домик","дом с крышей","небольшой дом"],"солнце":["солнце","яркое солнце","солнышко","солнце с лучами"],"сакура":["сакура","розовая сакура","цветущее дерево сакуры","цветущая сакура"]}
POSALT={"слева":["слева","в левой части","с левой стороны"],"по центру":["по центру","в центре","посередине"],"справа":["справа","в правой части","с правой стороны"]}
def caption(combo,seed,canonical=False):
    k,p=combo;r=random.Random(seed)
    if canonical:return k+" "+p
    a=r.choice(ALIASES[k]);b=r.choice(POSALT[p])
    return r.choice([a+" "+b,b+" "+a,"нарисуй "+a+" "+b,"изобрази "+a+" "+b,"рисунок "+GEN[k]+" "+b,"картинка: "+a+" "+b])
def tint(c,r,k=10):return tuple(max(0,min(255,x+r.randint(-k,k))) for x in c)
def draw(combo,seed):
    k,p=combo;r=random.Random(seed);im=Image.new("RGB",(64,64),tint((20,23,26),r,4));d=ImageDraw.Draw(im);cx={"слева":17,"по центру":32,"справа":47}[p]+r.randint(-1,1);cy=33+r.randint(-2,2);s=r.randint(10,13)
    if k in ("дерево","сакура"):
        trunk=tint((151,94,49),r);d.rounded_rectangle((cx-3,cy-2,cx+3,cy+s+5),radius=1,fill=trunk)
        # Clear crown/trunk rather than an unstructured colored blob.
        col=tint((230,122,161) if k=="сакура" else (41,170,75),r,12)
        for ox,oy,rs in ((0,-9,8),(-7,-3,7),(7,-3,7),(0,0,8)):
            rr=max(5,rs+r.randint(-1,1));x=cx+ox;y=cy+oy
            d.ellipse((x-rr,y-rr,x+rr,y+rr),fill=tint(col,r,8))
        if k=="сакура":
            for _ in range(5):
                x=cx+r.randint(-7,7);y=cy+r.randint(-10,0);d.ellipse((x-1,y-1,x+1,y+1),fill=(250,196,219))
    elif k=="гора":
        top=cy-s;bottom=cy+s;c=tint((128,147,177),r,12);d.polygon([(cx,top),(cx-s,bottom),(cx+s,bottom)],fill=c)
        d.polygon([(cx,top),(cx-6,top+10),(cx,top+7),(cx+6,top+11)],fill=tint((243,245,248),r,5))
        d.polygon([(cx,top+7),(cx+6,top+11),(cx+s,bottom),(cx+1,bottom)],fill=tint((83,107,139),r,8))
    elif k=="дом":
        b=cy+s;roof=cy-s;top=cy-2;w=s-2;d.rectangle((cx-w,top,cx+w,b),fill=tint((224,174,107),r,15))
        d.polygon([(cx,roof),(cx-s-2,top),(cx+s+2,top)],fill=tint((174,62,47),r,12))
        d.rectangle((cx-3,b-9,cx+3,b),fill=tint((80,49,32),r));d.rectangle((cx-w+2,top+3,cx-w+6,top+7),fill=(255,231,140));d.rectangle((cx+w-6,top+3,cx+w-2,top+7),fill=(255,231,140))
    elif k=="солнце":
        rad=s-4;c=tint((245,197,47),r,8);d.ellipse((cx-rad,cy-rad,cx+rad,cy+rad),fill=c)
        for j in range(8):
            a=math.pi*j/4;d.line((round(cx+(rad+2)*math.cos(a)),round(cy+(rad+2)*math.sin(a)),round(cx+(rad+6)*math.cos(a)),round(cy+(rad+6)*math.sin(a))),fill=c,width=3)
    else:raise ValueError("training class")
    return torch.from_numpy(np.asarray(im,dtype=np.float32).copy()).permute(2,0,1)/127.5-1
