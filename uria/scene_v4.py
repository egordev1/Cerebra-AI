"""Original 64x64 training scenes. Used ONLY to create supervision, never to generate inference output."""
import itertools,random,re
import numpy as np
from PIL import Image,ImageDraw
import torch
from shapes import VOCAB as SHAPE_VOCAB,tokens as shape_tokens,draw as draw_shape
# Captions are ordinary strings; this tokenizer has no semantic whitelist or prompt parser.
# Stable word/subword ids, fully learned embedding in model. Hash collisions may limit accuracy.
import hashlib,unicodedata
VOCAB_SIZE=1024
TOKENIZER={"type":"hashed_word_char_trigram_v1","vocab_size":VOCAB_SIZE,"max_words":24,"max_tokens":160}
def tokenize(text):
    text=unicodedata.normalize("NFKC",str(text)).lower().replace("ё","е")
    words=re.findall(r"[^\W_]+",text,flags=re.UNICODE)[:24]
    features=[]
    for w in words:
        features.extend(["w:"+w]*2)
        q="^"+w+"$"
        features.extend("c:"+q[i:i+3] for i in range(len(q)-2))
    if not features:features=["w:<empty>"]
    ids=[1+int.from_bytes(hashlib.blake2s(f.encode(),digest_size=4).digest(),"little")%(VOCAB_SIZE-1) for f in features[:160]]
    return torch.tensor(ids+[0]*(160-len(ids)),dtype=torch.long)
SCENES=list(itertools.product(("лес","горы","озеро"),("обычный","япония"),("зелень","сакура","снег"),("день","закат")))
HOLD={("лес","япония","сакура","закат"),("горы","обычный","снег","день"),("озеро","япония","сакура","день"),("лес","обычный","зелень","закат")}
TRAIN=[c for c in SCENES if c not in HOLD]
def caption(combo,seed):
    kind,region,season,light=combo;r=random.Random(seed)
    obj=r.choice({"лес":["лес","лесная роща","деревья"],"горы":["горы","горный пейзаж","горная долина"],"озеро":["озеро","берег озера","водоём"]}[kind])
    # Variable word order, morphology and framing across training captions.
    region_text=r.choice(["в Японии","японский пейзаж","Япония"]) if region=="япония" else ""
    season_text=r.choice({"зелень":["зелёный пейзаж","зелёные деревья","с зеленью"],"сакура":["сакура","с розовыми сакурами","цветущая сакура"],"снег":["снег","снежный пейзаж","зимой"]}[season])
    light_text=r.choice(["днём","дневной свет","солнечный день"]) if light=="день" else r.choice(["закат","вечером","на закате"])
    parts=[obj,region_text,season_text,light_text];parts=[x for x in parts if x]
    if r.random()<.30:r.shuffle(parts)
    prefix=r.choice(["","нарисуй ","покажи ","иллюстрация: ","картинка "])
    return prefix+" ".join(parts)
def shape_caption(combo,seed):
    r=random.Random(seed);color,shape,pos=combo;pos=pos.replace("поцентру","по центру")
    parts=[color,shape,pos]
    if r.random()<.25:parts=[pos,color,shape]
    return r.choice(["","нарисуй ","покажи ","иллюстрация "])+" ".join(parts)
def tint(rgb,r,k=8):return tuple(max(0,min(255,x+r.randint(-k,k))) for x in rgb)
def scene(combo,seed):
    kind,region,season,light=combo;r=random.Random(seed)
    im=Image.new("RGB",(64,64));d=ImageDraw.Draw(im)
    sky0=(81,153,194) if light=="день" else (87,50,113)
    sky1=(182,211,213) if light=="день" else (247,161,99)
    sky0=tint(sky0,r);sky1=tint(sky1,r)
    horizon=r.randint(34,40)
    for y in range(64):
        f=min(1.,y/horizon);d.line((0,y,63,y),fill=tuple(round(a*(1-f)+b*f) for a,b in zip(sky0,sky1)))
    sx=r.randint(9,53);sy=r.randint(8,19);rad=r.randint(3,6)
    d.ellipse((sx-rad,sy-rad,sx+rad,sy+rad),fill=tint((248,230,174) if light=="день" else (255,209,116),r,5))
    # Layered silhouette of distant mountains; distinct large peak for mountain caption.
    for layer in range(2):
        peak=r.randint(10,24) if kind=="горы" else r.randint(23,31)
        cx=r.randint(23,43);base=horizon+layer*2
        color=tint((91,113,139) if light=="день" else (107,75,113),r,12)
        d.polygon([(0,base-3),(r.randint(5,14),base-10),(cx,peak),(r.randint(46,57),base-12),(63,base-2),(63,base+6),(0,base+6)],fill=color)
        if kind=="горы" and season=="снег":d.polygon([(cx,peak),(cx-8,peak+10),(cx-3,peak+8),(cx,peak+11),(cx+4,peak+8),(cx+8,peak+12)],fill=(226,235,239))
    ground=tint((101,133,67) if season=="зелень" else (122,125,94) if season=="сакура" else (204,218,220),r)
    d.rectangle((0,horizon,63,63),fill=ground)
    if kind=="озеро":
        water=tint((69,134,170) if light=="день" else (135,91,143),r)
        d.polygon([(5,horizon),(57,horizon),(63,63),(0,63)],fill=water)
        for _ in range(22):
            y=r.randint(horizon+2,62);x=r.randint(1,59)
            d.line((x,y,min(63,x+r.randint(2,7)),y),fill=tint(water,r,19))
    if kind=="лес":
        path=tint((143,112,82) if season!="снег" else (175,180,185),r)
        center=r.randint(26,39);d.polygon([(center-2,horizon),(center+2,horizon),(center+13,63),(center-10,63)],fill=path)
    # Trees: broad blossoms or green conifers. Perspective and varied silhouettes.
    tree_n=r.randint(8,13) if kind=="лес" else r.randint(3,6)
    for i in range(tree_n):
        y=r.randint(horizon+1,60);z=(y-horizon)/(63-horizon);h=int(9+15*z)+r.randint(-2,3)
        x=r.choice([r.randint(-2,23),r.randint(42,65)]) if kind in ("лес","озеро") else r.randint(-3,67)
        trunk=tint((90,58,50),r);d.line((x,y,x+r.randint(-1,1),y-h),fill=trunk,width=max(1,int(1+z*2)))
        if season=="сакура":
            crown=tint((227,146,176),r,20)
            for _ in range(7):
                xx=x+r.randint(-h//3,h//3);yy=y-h+r.randint(-h//4,h//4);rr=r.randint(max(2,h//6),max(3,h//3))
                d.ellipse((xx-rr,yy-rr,xx+rr,yy+rr),fill=tint(crown,r,12))
        else:
            c=tint((38,91,62) if season=="зелень" else (84,110,102),r,14)
            for j in range(3):
                top=y-h+j*h//5;w=int(h*(.26+.1*j));d.polygon([(x,top),(x-w,top+h//2),(x+w,top+h//2)],fill=tint(c,r,10))
                if season=="снег":d.line((x-w,top+h//2,x,top,x+w,top+h//2),fill=(211,225,230),width=1)
    if region=="япония":
        # Stylized torii silhouette; an original simple semantic training feature.
        gx=r.randint(25,39);gy=horizon+r.randint(8,13);w=r.randint(10,15);h=r.randint(12,18);red=tint((159,43,38),r)
        d.line((gx-w//2+2,gy,gx-w//2+2,gy-h),fill=red,width=2)
        d.line((gx+w//2-2,gy,gx+w//2-2,gy-h),fill=red,width=2)
        d.line((gx-w//2,gy-h+4,gx+w//2,gy-h+4),fill=red,width=2)
        d.line((gx-w//2-2,gy-h,gx+w//2+2,gy-h),fill=tint((116,37,35),r),width=3)
    return torch.from_numpy(np.asarray(im,dtype=np.float32).copy()).permute(2,0,1)/127.5-1
