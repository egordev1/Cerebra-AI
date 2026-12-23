"""V20: answer-side discrimination and conditional context swaps; training only."""
import collections,json,random,re,hashlib
from pathlib import Path
import torch
from torch.nn import functional as F
from .model import Model
from .tokenizer import ByteBPE,PAD
from .train import encode_dialog,generate,sha,model_hash
from .continue_training import collate,last_only,load_previous
from .v19_objectives import per_answer, prompt
from .v18_train import instr_score
def kind(a):
 a=a.strip()
 if re.fullmatch(r"\d{1,4}(?:\s*года?)?",a):return "number"
 if re.fullmatch(r"[А-ЯЁ][а-яё-]{2,30}(?:\s+[А-ЯЁ][а-яё-]{2,30}){0,2}",a):return "proper"
 if re.fullmatch(r"[а-яё-]{3,30}(?:\s+[а-яё-]{3,30}){0,2}",a):return "word"
 return "other"
def normalize(a):return " ".join(re.findall(r"\w+",a.casefold().replace("ё","е")))
def exact_span(r):
 a=r["answer"];c=r["context"];pat=r"(?<!\w)"+re.escape(a)+r"(?!\w)"
 return list(re.finditer(pat,c,re.I))
def pool(qa,tydi):
 out={s:[] for s in ("train","dev","audit")}
 for r in qa:
  out[r["split"]].append(dict(r,source="rubq"))
 for row in tydi:
  if row["kind"]=="tydi":
   out[row["split"]].append(dict(row,work="tydi:"+row["title"],source="tydi"))
 return out
def ready(tok,p):
 out={}
 for s,rows in p.items():
  out[s]=[]
  for r in rows:
   if not exact_span(r) or kind(r["answer"])=="other" or len(tok.encode(r["answer"]))>20:continue
   if encode_dialog(tok,[(prompt(r),r["answer"])]) is None:continue
   out[s].append(r)
 assert min(len(out[s]) for s in ("dev","audit"))>=60 and len(out["train"])>=500,{s:len(v) for s,v in out.items()}
 assert not ({(r["source"],r["work"]) for r in out["train"]}&{(r["source"],r["work"]) for s in ("dev","audit") for r in out[s]})
 return out
def novel_value(split,rng):
 # Distinct syllable prefix per split; synthetic names are not claims of real-world truth.
 prefix={"train":("Лар","Фен","Вер","Сол","Тир","Рав"),"dev":("Нев","Урс","Хел"),"audit":("Дэр","Кса","Мэв")}[split]
 return rng.choice(prefix)+rng.choice(("вен","рин","тор","мар","цер","фал","бор","дол"))+rng.choice(("ис","он","ет","ар","ин","ум","ель"))
def eligible_swap(r):
 a=r["answer"];m=exact_span(r)
 if kind(a)!="proper" or " " in a or len(m)!=1 or normalize(a) in normalize(r["question"]):return False
 root=normalize(a)[:-2]
 if len(root)>=4 and any(w.startswith(root) and w!=normalize(a) for w in re.findall(r"\w+",r["context"].casefold().replace("ё","е"))):return False
 return True
def swap(tok,r,split,rng):
 if not eligible_swap(r):return None
 a=r["answer"];m=exact_span(r)[0];c=r["context"]
 for _ in range(10):
  v=novel_value(split,rng)
  if v.casefold() not in c.casefold() and v.casefold() not in r["question"].casefold():break
 else:return None
 b=c[:m.start()]+v+c[m.end():]
 p=lambda t:f"Условный текст: {t}\nВопрос: {r['question']}\nОтвет только по этому условию."
 p1,p2=p(c),p(b)
 z=[encode_dialog(tok,[(p1,a)]),encode_dialog(tok,[(p1,v)]),encode_dialog(tok,[(p2,v)]),encode_dialog(tok,[(p2,a)])]
 if not all(z):return None
 return z,dict(id=r["id"],work=r["work"],source=r["source"],prompt_original=p1,prompt_swapped=p2,actual=a,changed=v)
def swap_examples(tok,rows,split,limit):
 rng=random.Random({"train":20001,"dev":20002,"audit":20003}[split]);z=[];rows=list(rows);rng.shuffle(rows);seen=set()
 for r in rows:
  p=swap(tok,r,split,rng)
  if not p:continue
  if p[1]["changed"] in seen:continue
  seen.add(p[1]["changed"]);z.append(p)
  if len(z)>=limit:break
 return z
def response_rank(m,tok,rows,pool,rng):
 z=[]
 for r in rows:
  a=r["answer"];ak=kind(a);p=prompt(r);fit=[]
  for _ in range(160):
   other=rng.choice(pool);b=other["answer"]
   if other["work"]==r["work"] or kind(b)!=ak or normalize(a)==normalize(b) or normalize(b) in normalize(r["context"]) or normalize(a) in normalize(b) or abs(len(tok.encode(a))-len(tok.encode(b)))>3:continue
   good=encode_dialog(tok,[(p,a)]);bad=encode_dialog(tok,[(p,b)])
   if good and bad:fit=[good,bad];break
  if fit:z.extend(fit)
 if not z:raise ValueError("No verifiably mismatched response")
 x,y=collate(z);nll=per_answer(m,x,y);good,bad=nll[::2],nll[1::2]
 return good.mean()+.4*F.softplus(.6+good-bad).mean(),x,y,float((bad-good).mean().detach())
def swap_rank(m,examples):
 z=[q for rows,meta in examples for q in rows];x,y=collate(z);nll=per_answer(m,x,y);good=nll[::2];bad=nll[1::2]
 return good.mean()+.45*F.softplus(.6+good-bad).mean(),x,y,float((bad-good).mean().detach())
@torch.no_grad()
def swap_eval(m,tok,examples):
 out=[];m.eval()
 for z,r in examples:
  a=generate(m,tok,r["prompt_original"],limit=28);b=generate(m,tok,r["prompt_swapped"],limit=28)
  ea,_=instr_score(a["text"],r["actual"]);eb,_=instr_score(b["text"],r["changed"])
  pa=bool(ea and a["ended"] and a["valid_utf8"]);pb=bool(eb and b["ended"] and b["valid_utf8"])
  x,y=collate(z);nll=per_answer(m,x,y);rank_a=bool(nll[0]<nll[1]);rank_b=bool(nll[2]<nll[3])
  out.append(dict(**r,original=a,swapped=b,original_exact=pa,swapped_exact=pb,both_exact=pa and pb,both_rank=rank_a and rank_b))
 return dict(count=len(out),original_exact=sum(r["original_exact"] for r in out),swapped_exact=sum(r["swapped_exact"] for r in out),both_exact=sum(r["both_exact"] for r in out),both_rank=sum(r["both_rank"] for r in out),rows=out)
def qa_breakdown(report):
 out=collections.defaultdict(lambda:[0,0])
 for r in report["rows"]:
  k=kind(r["reference"]);out[k][0]+=int(r["exact"]);out[k][1]+=1
 return dict(out)
def build(tok,qa,tydi):
 source=ready(tok,pool(qa,tydi));sw={s:swap_examples(tok,source[s],s,n) for s,n in (("train",600),("dev",32),("audit",48))}
 assert len(sw["train"])>=50 and min(len(sw[s]) for s in ("dev","audit"))>=12,{s:len(v) for s,v in sw.items()}
 sets={s:{r["changed"] for _,r in v} for s,v in sw.items()}
 assert not sets["train"]&(sets["dev"]|sets["audit"]) and not sets["dev"]&sets["audit"]
 return source,sw
def smoke(directory,qa,tydi):
 torch.set_num_threads(2);torch.manual_seed(2000);rng=random.Random(2000)
 d=Path(directory);tok=ByteBPE.load(d/"tokenizer.json");th=sha(d/"tokenizer.json")
 assert sha(d/"diagnostic-dev.pt")=="45227988648604742e91beb46ebd6ea8579bd4a8cec82bed994194fa8c45ca0e"
 m=Model();ck=load_previous(d/"diagnostic-dev.pt",th,"dialog");m.load_state_dict(ck["weights"]);before=model_hash(m);assert before=="cc4764e7fe48327b607f878195b0c309996e3cbf1770737c21261da5f87ad331";assert sum(p.numel() for p in m.parameters())==10105920
 qa=[json.loads(l) for l in open(qa)];tydi=[json.loads(l) for l in open(tydi)]
 src,sw=build(tok,qa,tydi);dev=swap_eval(m,tok,sw["dev"][:6]);o=torch.optim.AdamW(m.parameters(),lr=7e-6);step=[]
 for tag in ("ANSWER_SIDE_RANK","COUNTERFACTUAL_RANK"):
  o.zero_grad(set_to_none=True);m.train()
  if tag=="ANSWER_SIDE_RANK":v,x,y,gap=response_rank(m,tok,rng.sample(src["train"],4),src["train"],rng)
  else:v,x,y,gap=swap_rank(m,rng.sample(sw["train"],2))
  assert torch.isfinite(v);v.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);o.step();step.append((tag,float(v.detach()),gap))
 assert model_hash(m)!=before
 print("V20_LOCAL_SMOKE",json.dumps(dict(source={s:len(v) for s,v in src.items()},swaps={s:len(v) for s,v in sw.items()},baseline_dev={k:v for k,v in dev.items() if k!="rows"},optimizer=step),ensure_ascii=False),flush=True)
if __name__=="__main__":
 import sys
 smoke(*sys.argv[1:])

