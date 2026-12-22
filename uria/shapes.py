"""Original algorithmic geometry data, no downloaded images or third-party assets."""
import itertools,random
import numpy as np
from PIL import Image,ImageDraw
import torch

COLORS={"красный":(225,53,56),"зелёный":(46,189,84),"синий":(65,111,237),"жёлтый":(235,202,45)}
SHAPES=("круг","квадрат","треугольник")
POSITIONS=("слева","поцентру","справа")
WORDS=list(COLORS)+list(SHAPES)+list(POSITIONS)
VOCAB={word:i+1 for i,word in enumerate(WORDS)}
ALL=list(itertools.product(COLORS,SHAPES,POSITIONS))
# Composition-held-out examples; all individual words appear in training.
HOLDOUT={("красный","треугольник","справа"),("зелёный","круг","слева"),("синий","квадрат","поцентру"),("жёлтый","треугольник","слева")}
TRAIN=[x for x in ALL if x not in HOLDOUT]

def tokens(prompt):
    """Explicit tiny grammar; reject unknown prompts rather than misrepresent broad capabilities."""
    parts=prompt.strip().lower().replace("зеленый","зелёный").replace("желтый","жёлтый").replace("по центру","поцентру").split()
    if len(parts)!=3 or parts[0] not in COLORS or parts[1] not in SHAPES or parts[2] not in POSITIONS:
        raise ValueError("Поддерживаются только цвет, фигура и положение: например «красный круг слева».")
    return torch.tensor([VOCAB[x] for x in parts],dtype=torch.long)
def draw(combo,seed,size=32):
    color,shape,pos=combo;r=random.Random(seed)
    # Original simple shapes. Disjoint seeds across train/validation; no image files fetched.
    c=tuple(max(0,min(255,x+r.randint(-8,8))) for x in COLORS[color])
    bg=tuple(r.randint(16,30) for _ in range(3));im=Image.new("RGB",(size,size),bg);d=ImageDraw.Draw(im)
    cx=int(size*{"слева":.25,"поцентру":.5,"справа":.75}[pos])+r.randint(-1,1)
    cy=size//2+r.randint(-size//12,size//12)
    rad=r.randint(max(3,size//7),max(4,size//5))
    box=(cx-rad,cy-rad,cx+rad,cy+rad)
    if shape=="круг":d.ellipse(box,fill=c)
    elif shape=="квадрат":d.rectangle(box,fill=c)
    else:d.polygon([(cx,cy-rad),(cx-rad,cy+rad),(cx+rad,cy+rad)],fill=c)
    return torch.from_numpy(np.asarray(im,dtype=np.float32).copy()).permute(2,0,1)/127.5-1
def batch(n,seed,split="train",size=32):
    combos=sorted(HOLDOUT) if split=="heldout" else TRAIN
    offset={"train":0,"validation":10_000_000,"heldout":20_000_000}[split]
    r=random.Random(seed+offset);images=[];labels=[]
    for i in range(n):
        combo=r.choice(combos);images.append(draw(combo,r.randrange(1<<50)+offset,size));labels.append(tokens(" ".join(combo)))
    return torch.stack(images),torch.stack(labels)
