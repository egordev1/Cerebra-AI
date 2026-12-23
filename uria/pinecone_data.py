"""Original vector-drawn training-only illustrations. No reference copy, inference never calls make()."""
import math,random
from PIL import Image,ImageDraw
import numpy as np
import torch
CAPTIONS=("дедушка из сосновой шишки","шишка с большими глазами и светлыми усами","бородатый дедушка-шишка","персонаж из шишки с длинными усами","сказочная шишка с лицом старика","старичок из сосновой шишки")
FAMILIES={"train":[(.25,.62,"oval","paper"),(.32,.68,"taper","dark"),(.28,.73,"taper","paper"),(.35,.58,"oval","cream")],"dev":[(.29,.66,"oval","cream"),(.31,.64,"taper","paper")],"audit":[(.26,.76,"taper","cream"),(.36,.61,"oval","dark")]}
def make(seed,split="train",resolution=128):
    assert split in FAMILIES and resolution in (128,512)
    r=random.Random(seed+{"train":10000000,"dev":20000000,"audit":30000000}[split])
    wf,hf,body,bg=FAMILIES[split][r.randrange(len(FAMILIES[split]))]
    w=int(resolution*wf);h=int(resolution*hf);cx=resolution//2+r.randint(-resolution//16,resolution//16);cy=resolution//2+r.randint(-resolution//24,resolution//24)
    pal={"paper":(222,207,177),"dark":(35,30,26),"cream":(238,228,199)}
    tint=lambda a,j=8:tuple(max(0,min(255,x+r.randint(-j,j))) for x in a)
    im=Image.new("RGB",(resolution,resolution),tint(pal[bg]));d=ImageDraw.Draw(im)
    x0,y0=cx-w//2,cy-h//2;x1,y1=cx+w//2,cy+h//2
    d.ellipse((x0,y0,x1,y1),fill=tint((103,66,38)))
    nr=r.randint(8,12);ncol=r.randint(4,6);dy=h/nr;sw=w/ncol
    for row in range(nr):
        yy=y0+(row+.65)*dy;f=(math.sin(math.pi*(row+.7)/(nr+.4)))**(.75 if body=="taper" else .5)
        for col in range(ncol+1):
            xx=cx+((col-ncol/2)+(0.5 if row%2 else 0))*sw*f
            if abs(xx-cx)>w*f*.48:continue
            ww=sw*f*.62;dd=dy*.74
            poly=[(xx-ww,yy-dd*.2),(xx-ww*.55,yy-dd*.63),(xx+ww*.55,yy-dd*.63),(xx+ww,yy-dd*.1),(xx+ww*.43,yy+dd*.52),(xx,yy+dd*.91),(xx-ww*.43,yy+dd*.52)]
            d.polygon([(round(x),round(y)) for x,y in poly],fill=tint((147,97,56),20),outline=(84,52,28))
            d.line((round(xx-ww*.55),round(yy-dd*.45),round(xx),round(yy-dd*.63),round(xx+ww*.45),round(yy-dd*.45)),fill=tint((192,137,83),12),width=max(1,resolution//128))
    ey=cy-h*.14;er=max(2,round(w*.12));dist=w*.22
    for sign in (-1,1):
        ex=cx+sign*dist;d.ellipse((ex-er,ey-er,ex+er,ey+er),fill=(246,235,208),outline=(70,45,31))
        pr=max(1,er//3);px=ex+r.uniform(-er*.13,er*.13);d.ellipse((px-pr,ey-pr,px+pr,ey+pr),fill=(48,39,30))
    ny=ey+er*.9;d.ellipse((cx-er*.55,ny-er*.28,cx+er*.55,ny+er*.55),fill=tint((164,111,69)))
    my=ny+er*.45;mw=w*r.uniform(.40,.52);mh=h*r.uniform(.17,.23);th=max(2,int(er*.72))
    for sign in (-1,1):
        pts=[(cx,my),(cx+sign*mw*.25,my-th*.45),(cx+sign*mw*.72,my+mh*.25),(cx+sign*mw*.95,my+mh),(cx+sign*mw*.5,my+mh*.63),(cx+sign*mw*.19,my+mh*.2)]
        d.polygon([(round(x),round(y)) for x,y in pts],fill=tint((238,224,190),9),outline=(119,91,62))
    cap=CAPTIONS if split=="train" else ("изобрази пожилого лесного персонажа из шишки","усатая шишка со старческим лицом")
    caption=cap[r.randrange(len(cap))]
    pixels=np.asarray(im,dtype=np.float32).copy()
    rng=np.random.default_rng(seed+{"train":41000000,"dev":42000000,"audit":43000000}[split]);yy,xx=np.mgrid[:resolution,:resolution]
    shade=1-.07*((xx-resolution/2)**2+(yy-resolution/2)**2)/(resolution/2)**2
    grain=rng.normal(0,1.8,(resolution,resolution,1));pixels=np.clip(pixels*shade[:,:,None]+grain,0,255)
    return torch.from_numpy(pixels.astype(np.float32)).permute(2,0,1)/127.5-1,caption
