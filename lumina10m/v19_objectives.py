"""V19 genuine Russian context-conditioned objectives. No runtime fallback; no generated teacher labels."""
import collections, json,random, re
from pathlib import Path
import torch
from torch.nn import functional as F
from .model import Model,CONFIG
from .train import encode_dialog,generate,sha,model_hash,loss
from .tokenizer import ByteBPE,PAD,END
from .continue_training import collate,load_previous,last_only
from .v18_train import instr_score
def prompt(r,context=None,variant=0):
 c=r["context"] if context is None else context
 q=r["question"]
 return [f"Текст: {c}\nВопрос: {q}\nОтветь по тексту.",f"Прочитай: {c}\n{q}\nКраткий ответ:",f"По отрывку «{c}» ответь на вопрос: {q}"][variant%3]
def row(tok,r,context=None,variant=0):
 if variant==3:
  c=r["context"] if context is None else context
  return last_only(tok,[("Прочитай этот текст: "+c,"Прочитал текст."),(r["question"],r["answer"])])
 return encode_dialog(tok,[(prompt(r,context,variant),r["answer"])])
def prepare(tok,qa,docs):
 data={s:[r for r in qa if r["split"]==s and all(row(tok,r,variant=i) for i in range(4))] for s in ("train","dev","audit")}
 groups={s:{r["work"] for r in docs if r["split"]==s}|{r["work"] for r in data[s]} for s in data}
 assert all(not groups[a]&groups[b] for a,b in (("train","dev"),("train","audit"),("dev","audit")))
 texts={s:[] for s in data}
 for r in docs:
  ids=tok.encode(r["text"])+[END]
  texts[r["split"]].extend((z[:-1],z[1:]) for i in range(0,len(ids)-1,128) if len(z:=ids[i:i+129])>=20)
 assert len(data["train"])>=250 and min(len(data[s]) for s in ("dev","audit"))>=25, {s:len(v) for s,v in data.items()}
 assert len(texts["train"])>=1000, {s:len(v) for s,v in texts.items()}
 return data,texts
def per_answer(m,x,y):
 z=F.cross_entropy(m(x).transpose(1,2),y,ignore_index=PAD,reduction="none").sum(1)
 return z/(y!=PAD).sum(1).clamp(min=1)
def qa_sft(m,tok,rows,rng):
 z=[row(tok,r,variant=rng.randrange(4)) for r in rows];assert all(z)
 x,y=collate(z);return per_answer(m,x,y).mean(),x,y
def contrast(m,tok,rows,pool,rng):
 z=[]
 for r in rows:
  variant=rng.randrange(3);good=row(tok,r,variant=variant);assert good
  ans=r["answer"].casefold()
  for _ in range(100):
   other=rng.choice(pool)
   if other["work"]==r["work"] or ans in other["context"].casefold() or other["answer"].casefold()==ans:continue
   bad=row(tok,r,other["context"],variant)
   if bad:break
  else:raise ValueError("No suitable independent negative context")
  z.extend([good,bad])
 x,y=collate(z);nll=per_answer(m,x,y);good,bad=nll[::2],nll[1::2]
 return good.mean()+.25*F.softplus(.4+good-bad).mean(),x,y,float((bad-good).mean().detach())
@torch.no_grad()
def qa_eval(m,tok,rows,limit=64):
 m.eval();rows=rows[:limit];out=[];refnll=[]
 for r in rows:
  p=prompt(r);a=generate(m,tok,p,limit=40);em,f1=instr_score(a["text"],r["answer"])
  ok=a["valid_utf8"] and a["nonempty"] and a["ended"]
  x,y=collate([row(tok,r)]);refnll.append(float(per_answer(m,x,y)[0]))
  out.append(dict(id=r["id"],work=r["work"],prompt=p,reference=r["answer"],generated=a,exact=bool(em and ok),f1=f1 if ok else 0.))
 return dict(count=len(out),exact=sum(r["exact"] for r in out),f1=sum(r["f1"] for r in out)/len(out),nll=sum(refnll)/len(out),rows=out)
@torch.no_grad()
def followup_eval(m,tok,rows,limit=16):
 out=[];m.eval()
 for r in rows[:limit]:
  lead="Прочитай этот текст: "+r["context"];first=generate(m,tok,lead,limit=12);answer=generate(m,tok,r["question"],prior=[(lead,first["text"])],limit=32);em,f1=instr_score(answer["text"],r["answer"]);ok=answer["valid_utf8"] and answer["ended"] and answer["nonempty"]
  out.append(dict(id=r["id"],work=r["work"],prior_prompt=lead,prior_generated=first,prompt=r["question"],reference=r["answer"],generated=answer,exact=bool(em and ok),f1=f1 if ok else 0.))
 return dict(count=len(out),exact=sum(r["exact"] for r in out),f1=sum(r["f1"] for r in out)/max(1,len(out)),rows=out)
@torch.no_grad()
def text_eval(m,rows,cap=2048):
 total=cnt=0
 for i in range(0,min(cap,len(rows)),24):
  x,y=collate(rows[i:min(i+24,cap)]);total+=float(loss(m,x,y,"sum"));cnt+=int((y!=PAD).sum())
 return dict(nll=total/max(cnt,1),tokens=cnt)
def smoke(v18dir,qa_path,docs_path):
 torch.set_num_threads(2);torch.manual_seed(1900);rng=random.Random(1900)
 tok=ByteBPE.load(Path(v18dir)/"tokenizer.json");th=sha(Path(v18dir)/"tokenizer.json")
 qa=[json.loads(l) for l in open(qa_path)];docs=[json.loads(l) for l in open(docs_path)];data,texts=prepare(tok,qa,docs)
 m=Model();assert sum(p.numel() for p in m.parameters())==10105920
 results={}
 for file in ("foundation-weights.pt","diagnostic-dev.pt"):
  ck=load_previous(Path(v18dir)/file,th,"dialog");m.load_state_dict(ck["weights"]);before=model_hash(m);assert before in ("0e3a9ccc2508f4261d2ac1c452fd827a5e2b08727e621ee2edd0a83c236c62d3","0f0e761f88a6ba473edf70641c35b8a5f80ecc6a869b99fdab243d76b9315301")
  results[file]=dict(qa=qa_eval(m,tok,data["dev"],8),text=text_eval(m,texts["dev"],64))
  o=torch.optim.AdamW(m.parameters(),lr=8e-6);m.train()
  step=[]
  for tag in ("LM","SFT","MULTITURN","CONTRAST"):
   o.zero_grad(set_to_none=True)
   if tag=="LM":
    x,y=collate(rng.sample(texts["train"],4));v=loss(m,x,y)
   elif tag=="SFT":v,x,y=qa_sft(m,tok,rng.sample(data["train"],4),rng)
   elif tag=="MULTITURN":
    x,y=collate([row(tok,z,variant=3) for z in rng.sample(data["train"],4)]);v=per_answer(m,x,y).mean()
   else:v,x,y,gap=contrast(m,tok,rng.sample(data["train"],4),data["train"],rng)
   assert torch.isfinite(v);v.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);o.step();step.append((tag,float(v.detach())))
  assert model_hash(m)!=before
  results[file]["optimizer_smoke"]=step
 print("V19_LOCAL_SMOKE",json.dumps(results,ensure_ascii=False),flush=True)
if __name__=="__main__":
 import sys
 smoke(*sys.argv[1:])

