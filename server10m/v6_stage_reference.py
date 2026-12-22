"""Generate actual Torch reference logits for JS parity test only."""
import argparse,json,sys
from pathlib import Path
import torch

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",required=True);p.add_argument("--weights",required=True)
    p.add_argument("--tokenizer",required=True);p.add_argument("--out",required=True)
    a=p.parse_args()
    sys.path.insert(0,a.source)
    from model import Model
    from tokenizer import ByteBPE,USER,BOT,END,PAD
    torch.set_num_threads(2)
    ck=torch.load(a.weights,map_location="cpu",weights_only=True)
    model=Model().eval();model.load_state_dict(ck["weights"])
    tok=ByteBPE.load(a.tokenizer)
    cases=[]
    with torch.no_grad():
        for q in ["Привет","Как тебя зовут?","Что изучает оптика?","Сколько будет 17 умножить на 6?"]:
            ids=[USER,*tok.encode(q),BOT];seq=list(ids);steps=[]
            for _ in range(48):
                logits=model(torch.tensor([seq]))[0,-1].clone()
                masked=logits.clone();masked[PAD:END]=float("-inf")
                prob=torch.softmax(masked,0)
                picked=int(masked.argmax());v,i=torch.topk(prob,5)
                steps.append(dict(logits=logits.tolist(),chosen=picked,top5=i.tolist(),probs=v.tolist()))
                if picked==END:break
                seq.append(picked)
            cases.append(dict(prompt=q,prompt_ids=ids,steps=steps))
    probes=["Ёж 🦔\n"," abc\t123","Привет, Lumina!","0123_٤५","a"*140+"!","A\x1cB\u0085C\ufeff"]
    Path(a.out).write_text(json.dumps(dict(cases=cases,tokenizer_probes=[dict(text=q,ids=tok.encode(q)) for q in probes]),ensure_ascii=False),encoding="utf-8")
if __name__=="__main__":main()
