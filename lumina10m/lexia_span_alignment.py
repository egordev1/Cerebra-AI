"""Training-only exact full-span copy alignment; pointer inference is unchanged."""
import re,torch
from torch.nn import functional as F
from .tokenizer import PAD
from .continue_training import collate
from .lexia_v6_train import focused_row
def positions(tok,ids):
    out=[];offset=0
    for i in ids:
        end=offset+len(tok.bytes[i]);out.append((offset,end));offset=end
    return out
def aligned_row(tok,r):
    base=focused_row(tok,r)
    if not base:return None
    x,y,w=base;prompt=r["prompt"].strip();answer=r["answer"].strip()
    pi=tok.encode(prompt);ai=tok.encode(answer)
    pp=positions(tok,pi);ap=positions(tok,ai)
    bprompt=prompt.encode();banswer=answer.encode()
    spans=[]
    if r.get("kind") in ("signature_copy","identifier_copy","integer_copy"):
        spans.append((0,len(banswer),banswer))
    else:
        for m in re.finditer(r"\d+",answer):
            spans.append((len(answer[:m.start()].encode()),len(answer[:m.end()].encode()),m.group().encode()))
        names=r.get("args",[])
        if names:
            for m in re.finditer(r"\b(?:"+"|".join(re.escape(n) for n in names)+r")\b",answer):
                spans.append((len(answer[:m.start()].encode()),len(answer[:m.end()].encode()),m.group().encode()))
    align=[-1]*(len(ai)+1)
    def token_span(pos,lo,hi):
        ix=[i for i,(a,b) in enumerate(pos) if a>=lo and b<=hi]
        if not ix or pos[ix[0]][0]!=lo or pos[ix[-1]][1]!=hi:return None
        return ix
    for lo,hi,word in spans:
        target=token_span(ap,lo,hi)
        if target is None:continue
        # Select one complete occurrence. The same contiguous positions supervise
        # every token of the entire identifier, literal or signature span.
        for match in re.finditer(rb"(?<![A-Za-z0-9_])"+re.escape(word)+rb"(?![A-Za-z0-9_])",bprompt):
            source=token_span(pp,match.start(),match.end())
            if source and len(source)==len(target) and [pi[k] for k in source]==[ai[k] for k in target]:
                for k,j in zip(target,source):align[k]=j+1  # USER at input index 0
                break
    prefix=len(y)-len(align)
    assert prefix>=0
    result=[-1]*prefix+align
    for i,j in enumerate(result):
        if j>=0:assert j<=i and x[j]==y[i]
    return x,y,w,result
def aligned_batch(rows,rng,n=4):
    rr=[rng.choice(rows) for _ in range(n)]
    x,y=collate([(r[0],r[1]) for r in rr])
    w=torch.nn.utils.rnn.pad_sequence([torch.tensor(r[2],dtype=torch.float32) for r in rr],batch_first=True,padding_value=0)
    a=torch.nn.utils.rnn.pad_sequence([torch.tensor(r[3],dtype=torch.long) for r in rr],batch_first=True,padding_value=-1)
    return x,y,w,a
def aligned_loss(m,x,y,w,a):
    logits,gate_logit,attn=m.parts(x)
    nll=F.cross_entropy(logits.transpose(1,2),y,ignore_index=PAD,reduction="none")
    valid=y!=PAD;positive=valid&(a>=0);neg=valid&~positive
    loc=attn.gather(2,a.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    # Correct entire span position, not just any source occurrence of a matching ID.
    alignment=(-(loc.clamp_min(1e-12).log())*positive).sum()/positive.sum().clamp_min(1)
    bce=F.binary_cross_entropy_with_logits(gate_logit.squeeze(-1),positive.float(),reduction="none")
    gate_loss=(bce*positive).sum()/positive.sum().clamp_min(1)+(bce*neg).sum()/neg.sum().clamp_min(1)
    ce=((nll*w).sum(1)/w.sum(1).clamp_min(1)).mean()
    return ce+.18*gate_loss+.55*alignment,dict(positive=int(positive.sum()),target=int(valid.sum()),attention_mean=float((loc.detach()*positive).sum()/positive.sum().clamp_min(1)))
