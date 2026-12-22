"""Function-preserving expansion of own Lumina V6. No foreign weights."""
import torch
from .model import Model,CONFIG
from .train import model_hash
CONFIG20=dict(CONFIG,layers=15)
OLD_BLOCKS=(0,2,4,6,8,10,12)
NEW_BLOCKS=(1,3,5,7,9,11,13,14)
PARAMS20=19_969_600
def expand(source):
    target=Model(CONFIG20);state=target.state_dict();old=source.state_dict()
    for name,val in old.items():
        dest=name
        if name.startswith("blocks."):
            _,idx,rest=name.split(".",2);idx=int(idx)
            dest=f"blocks.{OLD_BLOCKS[idx] if idx<7 else 15}.{rest}"
        state[dest]=val.detach().clone()
    for idx in NEW_BLOCKS:
        # Residual output exactly zero; internal Q/K/V and FF input stay random.
        # The new output projections receive gradients immediately.
        for suffix in ["proj.weight","proj.bias","ff.3.weight","ff.3.bias"]:
            state[f"blocks.{idx}.{suffix}"].zero_()
    target.load_state_dict(state)
    assert sum(p.numel() for p in target.parameters())==PARAMS20
    return target
def groups(m):
    inherited=[];new=[]
    for name,p in m.named_parameters():
        if name.startswith("blocks.") and int(name.split(".")[1]) in NEW_BLOCKS:new.append(p)
        else:inherited.append(p)
    assert sum(p.numel() for p in inherited)==10_105_920
    assert sum(p.numel() for p in new)==9_863_680
    return inherited,new
@torch.no_grad()
def parity(source,target,tok=None):
    source.eval();target.eval();g=torch.Generator().manual_seed(2020)
    rows=[torch.randint(0,2048,(1,n),generator=g) for n in (1,8,32,128)]
    if tok:
        from .tokenizer import USER,BOT
        rows.extend(torch.tensor([[USER,*tok.encode(q),BOT]]) for q in ["Привет","Как тебя зовут?","Что изучает оптика?"])
    error=0.
    for x in rows:
        a,b=source(x),target(x)
        error=max(error,float((a-b).abs().max()))
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    return dict(max_logit_error=error,sequence_count=len(rows),exact=True,source_hash=model_hash(source),expanded_initial_hash=model_hash(target))
