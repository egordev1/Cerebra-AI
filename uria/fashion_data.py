"""Fashion-MNIST real Zalando article images, MIT License.
Copyright (c) 2017 Zalando SE, https://tech.zalando.com
Source: https://github.com/zalandoresearch/fashion-mnist
Images originally 28x28 grayscale. We resize and lightly translate/flip; no synthetic object renderer.
License: https://github.com/zalandoresearch/fashion-mnist/blob/master/LICENSE
"""
import argparse,gzip,hashlib,struct,urllib.request,random,json
from pathlib import Path
import numpy as np
from PIL import Image
BASE="https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
SHA={
"train-images-idx3-ubyte.gz":"3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
"train-labels-idx1-ubyte.gz":"a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
"t10k-images-idx3-ubyte.gz":"346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
"t10k-labels-idx1-ubyte.gz":"67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5"}
MD5={"train-images-idx3-ubyte.gz":"8d4fb7e6c68d591d4c3dfef9ec88bf0d","train-labels-idx1-ubyte.gz":"25c81989df183df01b3e8a0aad5dffbe","t10k-images-idx3-ubyte.gz":"bef4ecab320f06d8554ea6380940ec79","t10k-labels-idx1-ubyte.gz":"bb300cfdad3c16e7a12a480ee83cd310"}
CLASSES={0:"футболка",1:"брюки",3:"платье",7:"кроссовок",8:"сумка",9:"ботинок"}
GEN={0:"футболки",1:"брюк",3:"платья",7:"кроссовка",8:"сумки",9:"ботинка"}
def acquire(folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    from concurrent.futures import ThreadPoolExecutor
    def one(name):
        p=folder/name
        if not p.exists():
            with urllib.request.urlopen(BASE+name,timeout=90) as f:raw=f.read(40*1024*1024)
        else:raw=p.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==SHA[name] and hashlib.md5(raw).hexdigest()==MD5[name],name
        if not p.exists():p.write_bytes(raw)
        print("FASHION_VERIFIED",name,len(raw),SHA[name],flush=True)
    with ThreadPoolExecutor(max_workers=4) as ex:list(ex.map(one,SHA))
def read(folder,prefix):
    a=gzip.decompress((Path(folder)/(prefix+"-images-idx3-ubyte.gz")).read_bytes());b=gzip.decompress((Path(folder)/(prefix+"-labels-idx1-ubyte.gz")).read_bytes())
    magic,n,h,w=struct.unpack(">IIII",a[:16]);m,n2=struct.unpack(">II",b[:8]);assert (magic,m,h,w)==(2051,2049,28,28) and n==n2
    x=np.frombuffer(a,dtype=np.uint8,offset=16).reshape(n,h,w).copy();y=np.frombuffer(b,dtype=np.uint8,offset=8).copy();return x,y
def splits(folder):
    x,y=read(folder,"train");xt,yt=read(folder,"t10k");assert len(x)==60000 and len(xt)==10000
    groups={}
    for k in CLASSES:
        ids=np.flatnonzero(y==k);g=np.random.default_rng(130045+k);g.shuffle(ids)
        testids=np.flatnonzero(yt==k);g.shuffle(testids)
        groups[k]={"generator":ids[:4000].tolist(),"judge_train":ids[4000:5500].tolist(),"judge_test":testids[:250].tolist()}
        assert len(set(groups[k]["generator"])&set(groups[k]["judge_train"]))==0
    return x,y,xt,yt,groups
def image(a,seed=None):
    rng=random.Random(seed if seed is not None else 0);src=Image.fromarray(a)
    if seed is not None and rng.random()<.5:src=src.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    n=rng.randint(48,54) if seed is not None else 52
    obj=src.resize((n,n),Image.Resampling.BICUBIC)
    im=Image.new("L",(64,64),0);dx=rng.randint(-3,3) if seed is not None else 0;dy=rng.randint(-3,3) if seed is not None else 0
    im.paste(obj,((64-n)//2+dx,(64-n)//2+dy));return im.convert("RGB")
def caption(k,seed,canonical=False):
    a=CLASSES[k];g=GEN[k];r=random.Random(seed)
    if canonical:return "чёрно-белый снимок "+g
    return r.choice(["чёрно-белый снимок "+g,"серое предметное фото "+g,"предметный снимок "+g,"покажи "+a+" на чёрном фоне","изображение "+g+" в оттенках серого","снимок "+g+" на тёмном фоне"])
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);a=p.parse_args();acquire(a.out);_,_,_,_,s=splits(a.out);print("FASHION_SPLITS",{k:{n:len(v) for n,v in g.items()} for k,g in s.items()},flush=True)
if __name__=="__main__":main()
