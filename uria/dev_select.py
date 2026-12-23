"""Development only: no existing test combinations or seeds used to select parent/checkpoint."""
import random,json,sys,time
from pathlib import Path
from PIL import Image
import torch
from native128_v20 import CFG,PARAMS,sample,load_v8,transfer,diagnostic,diagnostic_object,TOKENIZER,V8_SHA
from uria import Uria
from shapes import TRAIN as SHAPE_TRAIN
from objects_v6 import TRAIN,HOLD,KINDS
from scene_v4 import tokenize
from train import to_png,PROMPTS,tensor_hash
from conditional_v2 import sha_file
from dataclasses import asdict
V20_SHA="f3508064c453be2f179d131e416786953d59903bdcbc34a7f269ef25ae24c16b"
def load_v20(path):
    assert sha_file(path)==V20_SHA
    ck=torch.load(path,weights_only=True,map_location="cpu")
    assert ck["format"]=="uria-pixel-ddpm-x0-v20-native128" and ck["config"]==asdict(CFG) and ck["tokenizer"]==TOKENIZER and ck["text_pooling"]=="mean"
    m=Uria(CFG);m.load_state_dict(ck["weights"],strict=True)
    assert tensor_hash(m)=="4321a289c4de9e735c224b4cf1d0535d20b20b1a7960c9180e4a11acf537a990"
    assert sum(p.numel() for p in m.parameters())==PARAMS
    return m
def dev_rows():
    old={p for p,_ in PROMPTS}
    sh=[c for c in sorted(SHAPE_TRAIN) if " ".join(c) not in old]
    rng=random.Random(21000031);rng.shuffle(sh)
    out=[(" ".join(c),"shape",None,210771+i) for i,c in enumerate(sh[:8])]
    for i,k in enumerate(KINDS):
        options=sorted(c for c in TRAIN if c[0]==k)
        c=options[rng.randrange(len(options))];assert c not in HOLD
        out.append((" ".join(c),"object",c,210891+i))
    return out
@torch.no_grad()
def evaluate(m,folder=None,prefix="dev"):
    rows=[];start=time.monotonic()
    for i,(prompt,kind,combo,seed) in enumerate(dev_rows()):
        im=to_png(sample(m,tokenize(prompt)[None],seed=seed,steps=16)[0])
        assert im.size==(128,128)
        d=diagnostic(im.resize((32,32),Image.Resampling.NEAREST),prompt) if kind=="shape" else diagnostic_object(im.resize((64,64),Image.Resampling.BOX),combo)
        ok=bool(d["color_ok"] and d["position_ok"] and d["shape_ok"]) if kind=="shape" else bool(d["kind_ok"] and d["position_ok"])
        filename=f"{prefix}-{i:02}.png"
        if folder is not None:im.save(Path(folder)/filename)
        rows.append(dict(prompt=prompt,kind=kind,seed=seed,passed=ok,diagnostic=d,file=filename))
    shape=sum(x["passed"] for x in rows if x["kind"]=="shape");obj=sum(x["passed"] for x in rows if x["kind"]=="object")
    return dict(shape=shape,shape_count=8,object_proxy=obj,object_count=5,score=2*shape+obj,seconds=time.monotonic()-start,rows=rows)
if __name__=="__main__":
    torch.set_num_threads(2);out=Path(sys.argv[3]);out.mkdir(parents=True,exist_ok=True)
    a=transfer(load_v8(sys.argv[1]));b=load_v20(sys.argv[2])
    scores={"v8_transfer":evaluate(a,out,"v8-transfer"),"v20":evaluate(b,out,"v20")}
    (out/"dev-parent.json").write_text(json.dumps(scores,ensure_ascii=False,indent=2)+"\n")
    print({k:{x:v[x] for x in ("shape","object_proxy","score","seconds")} for k,v in scores.items()},flush=True)
