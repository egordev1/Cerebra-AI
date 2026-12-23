"""Own learned causal token-copy head, not an external copy rule or decoder repair."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .model import Model
from .expand20 import CONFIG20,PARAMS20
from .tokenizer import PAD,USER,BOT,END
PTR_DIM=64
POINTER_PARAMS=PARAMS20+2*CONFIG20["width"]*PTR_DIM+CONFIG20["width"]+1
class PointerModel(Model):
    def __init__(self):
        super().__init__(CONFIG20)
        d=CONFIG20["width"]
        self.copy_q=nn.Linear(d,PTR_DIM,bias=False)
        self.copy_k=nn.Linear(d,PTR_DIM,bias=False)
        self.copy_gate=nn.Linear(d,1)
        nn.init.zeros_(self.copy_gate.weight);nn.init.constant_(self.copy_gate.bias,-8.)
    def parts(self,x):
        if x.shape[1]>self.config["context"]:raise ValueError("Context limit")
        b,t=x.shape;h=self.blocks(self.embed(x)+self.pos(torch.arange(t,device=x.device)))
        vocab=F.softmax(self.head(h),dim=-1)
        query=self.copy_q(h);key=self.copy_k(h)
        scores=query@key.transpose(-1,-2)/math.sqrt(PTR_DIM)
        causal=torch.ones(t,t,dtype=torch.bool,device=x.device).tril()[None,:,:]
        valid_source=(x!=PAD)&(x!=USER)&(x!=BOT)&(x!=END)
        mask=causal&valid_source[:,None,:];available=mask.any(dim=-1,keepdim=True)
        attention=F.softmax(scores.masked_fill(~mask,-1e9),dim=-1)*mask
        attention=attention/attention.sum(-1,keepdim=True).clamp_min(1e-12)
        copied=torch.zeros_like(vocab).scatter_add_(2,x[:,None,:].expand(b,t,t),attention)
        gate_logit=self.copy_gate(h);gate=torch.sigmoid(gate_logit)*available
        distribution=(1-gate)*vocab+gate*copied
        return distribution.clamp_min(1e-12).log(),gate_logit,attention
    def forward(self,x):return self.parts(x)[0]
def transfer(source):
    m=PointerModel();missing,unexpected=m.load_state_dict(source.state_dict(),strict=False)
    assert not unexpected and set(missing)=={"copy_q.weight","copy_k.weight","copy_gate.weight","copy_gate.bias"}
    assert sum(p.numel() for p in m.parameters())==POINTER_PARAMS==20_010_881
    for name,p in source.state_dict().items():torch.testing.assert_close(m.state_dict()[name],p,atol=0,rtol=0)
    return m
def supervised_copy_loss(m,x,y,w):
    logits,gate_logit,attn=m.parts(x)
    nll=F.cross_entropy(logits.transpose(1,2),y,ignore_index=PAD,reduction="none")
    valid=y!=PAD
    # Training labels are based solely on known original target spans and prompt IDs.
    # No special copy rule operates at inference: gate and attention remain learned.
    prompt=(x==BOT).cumsum(1)==0
    source_ok=prompt&(x!=PAD)&(x!=USER)&(x!=BOT)&(x!=END)
    t=x.shape[1];causal=torch.ones(t,t,device=x.device,dtype=torch.bool).tril()[None,:,:]
    match=(x[:,None,:]==y[:,:,None])&source_ok[:,None,:]&causal
    positive=valid&(w>=3)&match.any(-1)
    mass=(attn*match).sum(-1)
    ce=((nll*w).sum(1)/w.sum(1).clamp_min(1)).mean()
    # Gate BCE is balanced to avoid over-copying punctuation. Train attention mass
    # only at known copyable literal/identifier target tokens.
    bce=F.binary_cross_entropy_with_logits(gate_logit.squeeze(-1),positive.float(),reduction="none")
    pos_count=positive.sum().clamp_min(1);neg=valid&~positive
    pos_loss=(bce*positive).sum()/pos_count;neg_loss=(bce*neg).sum()/neg.sum().clamp_min(1)
    pointer_loss=(-(mass.clamp_min(1e-12).log())*positive).sum()/pos_count
    obj=ce+.14*(pos_loss+neg_loss)+.35*pointer_loss
    return obj,dict(positive=int(positive.sum()),target=int(valid.sum()),mean_gate=float(torch.sigmoid(gate_logit.detach())[valid].mean()) if valid.any() else 0.)
@torch.no_grad()
def transfer_check(source,m):
    source.eval();m.eval();g=torch.Generator().manual_seed(707)
    errs=[];same=0;total=0
    for n in (1,8,32,128):
        x=torch.randint(0,2048,(1,n),generator=g)
        old=F.softmax(source(x),dim=-1);new=m(x).exp()
        errs.append(float((old-new).abs().max()));same+=int((old.argmax(-1)==new.argmax(-1)).sum());total+=n
        torch.testing.assert_close(new.sum(-1),torch.ones_like(new[:,:,0]),rtol=1e-5,atol=1e-5)
    assert max(errs)<.001
    return dict(max_probability_error=max(errs),argmax_equal=same,argmax_total=total,parameters=POINTER_PARAMS,extra_parameters=POINTER_PARAMS-PARAMS20)
