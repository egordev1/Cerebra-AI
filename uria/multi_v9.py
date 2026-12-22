"""Original two-object educational compositions, for training only; inference is diffusion."""
import itertools,random,re,unicodedata,hashlib
import numpy as np
from PIL import Image,ImageDraw
import torch
from scene_v4 import tokenize as tokenize_v1,TOKENIZER as OLD_TOKENIZER
from objects_v6 import KINDS,ALIASES,HOLD as SINGLE_HOLD,draw as object_draw
VOCAB_SIZE=2048
TOKENIZER={"type":"hashed_word_char_trigram_ordered_bigram_v2","vocab_size":VOCAB_SIZE,"old_vocabulary":1024,"max_words":24,"max_tokens":160}
def tokenize(text):
    raw=tokenize_v1(text);base=raw[raw!=0].tolist()
    words=re.findall(r"[^\W_]+",unicodedata.normalize("NFKC",str(text)).lower().replace("ё","е"),flags=re.UNICODE)[:24]
    ordered=[1024+int.from_bytes(hashlib.blake2s(("b:"+u+"|"+v).encode(),digest_size=4).digest(),"little")%1024 for u,v in zip(words,words[1:])]
    # All previous unigram/trigram features preserved; new learned features capture adjacent word ordering.
    out=(base+ordered)[:160]
    return torch.tensor(out+[0]*(160-len(out)),dtype=torch.long)
ALL=list(itertools.permutations(KINDS,2))
HOLD_EXPLICIT={("дом","дерево"),("сакура","дом"),("гора","солнце"),("дерево","гора")}
# Preserve every prior single-object held-out combination even in multi-object contexts.
TRAIN=[c for c in ALL if c not in HOLD_EXPLICIT and (c[0],"слева") not in SINGLE_HOLD and (c[1],"справа") not in SINGLE_HOLD]
HOLD=set(ALL)-set(TRAIN)
def caption(pair,seed,style):
    r=random.Random(seed)
    left,right=pair
    a=left if r.random()<.8 else r.choice(ALIASES[left]);b=right if r.random()<.8 else r.choice(ALIASES[right])
    parts=[a+" слева",b+" справа"]
    if r.random()<.5:parts.reverse()
    text=r.choice(["","нарисуй ","покажи ","иллюстрация "])+r.choice([" и ",", "]).join(parts)
    if style=="outdoor":text+=r.choice([" на траве"," на фоне неба"," на природе"])
    else:
        if r.random()<.3:text+=" на тёмном фоне"
    return text
def draw(pair,seed,style):
    r=random.Random(seed)
    if style=="outdoor":
        im=Image.new("RGB",(64,64));d=ImageDraw.Draw(im);h=r.randint(34,40)
        top=(r.randint(75,100),r.randint(140,167),r.randint(185,210));bot=(183,214,220)
        for y in range(h):
            f=y/max(h-1,1);d.line((0,y,63,y),fill=tuple(round(a*(1-f)+b*f) for a,b in zip(top,bot)))
        d.rectangle((0,h,63,63),fill=(76+r.randint(-9,9),127+r.randint(-9,9),70+r.randint(-9,9)))
        out=np.asarray(im,dtype=np.float32).copy()/127.5-1
    else:
        out=np.zeros((64,64,3),dtype=np.float32);out[:]=np.array([r.randint(17,25),r.randint(19,26),r.randint(20,29)])/127.5-1
    for i,k in enumerate(pair):
        pos=("слева","справа")[i]
        a=object_draw((k,pos),seed+17+i*101).permute(1,2,0).numpy()
        # Real target compositing from original procedural supervision, not used at model inference.
        mask=np.max(np.abs(a-a[0,0]),axis=-1)>.25
        out[mask]=a[mask]
    return torch.from_numpy(out).permute(2,0,1)
