"""Actual own Lumina token probabilities, no fabricated model outputs."""
import argparse, json, math, time
from pathlib import Path
import torch
from .model import Model,CONFIG
from .tokenizer import ByteBPE,PAD,USER,BOT,END
from .train import sha, model_hash, generate
PROMPTS=["Привет","Как тебя зовут?","Что изучает оптика?","Сколько будет 17 умножить на 6?"]
SPECIAL={PAD:"<PAD>",USER:"<USER>",BOT:"<BOT>",END:"<END>"}
def token_info(tok,idx):
    if idx in SPECIAL:return dict(id=idx,display=SPECIAL[idx],bytes_hex=None,utf8_fragment=False,special=True)
    b=tok.bytes[idx]
    try:
        display=b.decode("utf-8",errors="strict")
        fragment=False
        # Show whitespace unambiguously, while keeping bytes_hex as ground truth.
        display=display.replace(" ","␠").replace("\n","↵").replace("\t","⇥").replace("\r","␍")
    except UnicodeDecodeError:
        display="["+" ".join(f"{v:02x}" for v in b)+"]"
        fragment=True
    return dict(id=idx,display=display,bytes_hex=b.hex(),utf8_fragment=fragment,special=False)
@torch.no_grad()
def trace(model,tok,prompt,limit):
    model.eval()
    seq=[USER,*tok.encode(prompt),BOT]
    out=[];steps=[];ended=False
    begin=time.monotonic()
    for pos in range(min(limit,CONFIG["context"]-len(seq))):
        logits=model(torch.tensor([seq],dtype=torch.long))[0,-1].clone()
        # The exact mask used by the production-independent generate() evaluation.
        logits[PAD:END]=float("-inf")
        logits[tok.size:]=float("-inf")
        probabilities=torch.softmax(logits,dim=-1)
        if not torch.isfinite(probabilities).all() or abs(float(probabilities.sum())-1)>1e-5:
            raise RuntimeError("Invalid next-token distribution")
        chosen=int(logits.argmax())
        vals,ids=torch.topk(probabilities,5)
        top=[dict(token_info(tok,int(i)),probability=float(v)) for i,v in zip(ids,vals)]
        selected=dict(token_info(tok,chosen),probability=float(probabilities[chosen]))
        if chosen!=END:out.append(chosen)
        raw=b"".join(tok.bytes[i] for i in out)
        steps.append(dict(index=pos+1,selected=selected,top5=top,
                          other_probability=max(0.0,1.0-sum(float(v) for v in vals)),
                          accumulated_bytes_hex=raw.hex(),accumulated_text=raw.decode("utf-8",errors="replace")))
        if chosen==END:ended=True;break
        seq.append(chosen)
    raw=b"".join(tok.bytes[i] for i in out)
    try:reply=raw.decode("utf-8",errors="strict");valid=True
    except UnicodeDecodeError:reply=raw.decode("utf-8",errors="replace");valid=False
    check=generate(model,tok,prompt,limit=limit)
    actual=dict(text=reply,valid_utf8=valid,nonempty=bool(reply.strip()),ended=ended)
    if actual!=check:raise RuntimeError("Trace diverged from regular greedy generation")
    return dict(prompt=prompt,prompt_tokens=[token_info(tok,i) for i in [USER,*tok.encode(prompt),BOT]],
                answer=reply,valid_utf8=valid,ended=ended,steps=steps,elapsed_ms=round((time.monotonic()-begin)*1000),
                greedy_replay_matches=True)
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True);p.add_argument("--tokenizer",required=True);p.add_argument("--out",required=True)
    p.add_argument("--limit",type=int,default=128);p.add_argument("--threads",type=int,default=2)
    a=p.parse_args()
    if not 1<=a.limit<=128:raise ValueError("Token limit")
    out=Path(a.out)
    if out.exists():raise FileExistsError(out)
    torch.manual_seed(47);torch.set_num_threads(a.threads);torch.use_deterministic_algorithms(True,warn_only=True)
    ck=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
    th=sha(a.tokenizer)
    if ck.get("format")!="lumina10m-v1" or ck.get("phase")!="dialog" or ck.get("config")!=CONFIG or ck.get("tokenizer_sha256")!=th:
        raise ValueError("Wrong checkpoint or tokenizer")
    tokenizer=ByteBPE.load(a.tokenizer)
    model=Model().eval();model.load_state_dict(ck["weights"])
    result=dict(model="Own Lumina 10M, first dialogue checkpoint",source_run=51109033417,
                parameters=sum(v.numel() for v in model.parameters()),config=CONFIG,
                weights_sha256=model_hash(model),checkpoint_file_sha256=sha(a.checkpoint),tokenizer_sha256=th,
                top_k_shown=5,temperature=1.0,selection="greedy argmax from masked softmax distribution",
                explanation="Probabilities are model token probabilities conditional on the prompt and previous generated tokens, not confidence in factual truth or hidden reasoning. Whitespace markers and hex byte fragments are visual labels only.",
                prompts=[trace(model,tokenizer,q,a.limit) for q in PROMPTS])
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("TRACE_SUMMARY",json.dumps({k:v for k,v in result.items() if k!="prompts"}|{"prompts":[{k:v for k,v in r.items() if k not in ("steps","prompt_tokens")}|{"steps":len(r["steps"])} for r in result["prompts"]]},ensure_ascii=False),flush=True)
    # Individual records avoid truncating a very large one-line log.
    for r in result["prompts"]:
        for step in r["steps"]:print("TRACE_STEP",json.dumps({"prompt":r["prompt"],**step},ensure_ascii=False,separators=(",",":")),flush=True)
if __name__=="__main__":main()
