"""V13: own V11 grammar candidate + V6 chat anchor + grounded instruction following.
No foreign model weights, no inference-time rules."""
import argparse,collections,json,math,random,shutil,time
from pathlib import Path
import torch
from torch.nn import functional as F
from .model import Model,CONFIG
from .tokenizer import ByteBPE,PAD,USER,BOT,END
from .train import sha,model_hash,encode_dialog,dialog_batch,score,checkpoint,loss,generate
from .continue_training import atomic_json,last_only,collate,load_previous
from .v3_finetune import known_probes,known_set
from .v4_train import FastEncoder
from .v6_train import FlexibleSpans,answer_loss,role_lm_row,role_batch,role_loss,fresh as evaluate,full_eval,devset
from .v6_data import DEV as DEV6,VAL as VAL6
from .v8_train import pair_eval
from .v8_data import DEV_PAIR,AUDIT_PAIR,DEV as DEV8,AUDIT as AUDIT8,VAL as VAL8,pair_rows
from .v9_train import V6_HASH
V11_HASH="0f99aaae02983b20bbffcc0e503a513950fa5a1dbbc0f054db617fd72905227a"
PINS={"candidate-dialog.pt":"1b886127151fa9d30330c43b1e3d3543f1ea63b9567b57065c586cdcd7689e0b","lumina10-dialog-weights.pt":"79c6d8b41aca5a0f764a4cdb3952898c6e56fa4d672925c5c802b8f6376ee80b","lumina10-base.pt":"0432d29b1417d085c9ed60a72277eb38fd2368a19ae2a2b539f2951e5c7bc27d","tokenizer.json":"42534fbbef1620b2c1ebc1e31608463c6315d3be192ab0bbb0ff65638481517a","v1-rollback.pt":"691ddaf275c18b58102a4ea022353d8788e62b567e79d8a7c7be919d227edeb8","train-dialogues.json":"c1c8c964441daa47a8b74101970a5d178bf34282c4f60d86e7f938b64c459257","effective-corpus.jsonl":"d9cde5e6ff6942b91b3723e8d4047d24121a4fe95d68ea1ec49ce37a9ab722d9"}
from .v9_data import DEV9,AUDIT9,VAL9,FRESH20_DEV,FRESH20_AUDIT,reserved
from .prepare_tatoeba import norm as sentence_norm
from .prepare_qa import norm as qa_norm
from .heldout import normalized
@torch.no_grad()
def natural_eval(m,tok,records):
 out=[];losses=[];m.eval()
 for rec in records:
  d=rec["dialog"];row=encode_dialog(tok,d)
  if row:
   x,y=collate([row]);losses.append(float(F.cross_entropy(m(x).transpose(1,2),y,ignore_index=PAD)))
  prior=[];turns=[]
  for q,a in d:
   answer=generate(m,tok,q,prior=prior,limit=64)
   turns.append(dict(prompt=q,reference=a,generated=answer));prior.append((q,answer["text"]))
  out.append(dict(tree=rec["tree"],turns=turns))
 return dict(dialog_nll=sum(losses)/len(losses),count=len(out),ended=sum(t["generated"]["ended"] for r in out for t in r["turns"]),total_turns=sum(len(r["turns"]) for r in out),rows=out)
def strong_anchor(m,anchor,x,y):
 logits=m(x);ce=F.cross_entropy(logits.transpose(1,2),y,ignore_index=PAD)
 with torch.no_grad():target=F.softmax(anchor(x)/2,dim=-1)
 kl=F.kl_div(F.log_softmax(logits/2,dim=-1),target,reduction="none").sum(-1)*4
 mask=(y!=PAD)
 return .45*ce+.55*(kl*mask).sum()/mask.sum().clamp(min=1)
def sentence_rows(tok,records):
 result=[]
 for r in records:
  ids=tok.encode(r["text"])+[END]
  if 4<=len(ids)<=160:result.append((ids[:-1],ids[1:]))
 return result
@torch.no_grad()
def sentence_eval(m,tok,records,rows):
 m.eval();losses=[];examples=[]
 # Full independent holdout, all selected sentences, not used in training.
 for i in range(0,len(rows),32):
  x,y=collate(rows[i:i+32])
  nll=F.cross_entropy(m(x).transpose(1,2),y,ignore_index=PAD,reduction="sum")
  losses.append((float(nll),int((y!=PAD).sum())))
 for r in records[:8]:
  words=r["text"].split()
  prefix=" ".join(words[:max(2,len(words)//2)])+" "
  seq=tok.encode(prefix);out=[];ended=False
  for _ in range(48):
   logits=m(torch.tensor([seq],dtype=torch.long))[0,-1].clone()
   logits[PAD:END]=float("-inf");logits[tok.size:]=float("-inf")
   k=int(logits.argmax())
   if k==END:ended=True;break
   out.append(k);seq.append(k)
  try:text=tok.decode(out);valid=True
  except UnicodeDecodeError:text=tok.decode(out,errors="replace");valid=False
  examples.append(dict(id=r["id"],source_url=r["source_url"],prefix=prefix,reference=r["text"],generated=text,ended=ended,valid_utf8=valid))
 return dict(nll=sum(x for x,n in losses)/sum(n for x,n in losses),sampled_tokens=sum(n for x,n in losses),pool_size=len(rows),examples=examples)
def instruction_prompt(r,variant=0):
 if r["kind"]=="operation":return r["question"]
 patterns=["Прочитай текст: {context}\nВопрос: {question}\nОтветь кратко по тексту.","Текст: {context}\nОтветь на вопрос по тексту: {question}","Используй этот отрывок: {context}\n{question}"]
 return patterns[variant%len(patterns)].format(context=r["context"],question=r["question"])
def short_prompt(r,variant=0):
 import re
 pieces=re.split(r"(?<=[.!?])\s+",r["context"])
 matches=[s for s in pieces if r["answer"].casefold() in s.casefold()]
 if not matches:return instruction_prompt(r,variant)
 best=min(matches,key=len)
 if len(best)>300:return instruction_prompt(r,variant)
 other=next((x for x in pieces if x!=best and len(x)<=160),None)
 context=(best+" "+other if other and variant%2 else other+" "+best if other else best)
 return instruction_prompt(dict(r,context=context),variant)
def contrast_loss(m,tok,examples):
 rows=[]
 for q,pos,neg in examples:
  a=encode_dialog(tok,[(q,pos)]);b=encode_dialog(tok,[(q,neg)])
  if a and b:rows.extend([a,b])
 if not rows:raise RuntimeError("empty contrast batch")
 x,y=collate(rows)
 ce=F.cross_entropy(m(x).transpose(1,2),y,ignore_index=PAD,reduction="none").sum(1)/(y!=PAD).sum(1).clamp(min=1)
 return ce[::2].mean()+.35*F.softplus(.5+ce[::2]-ce[1::2]).mean(),x,y
def followup_dialog(r,variant=0):
 leads=["Прочитай этот отрывок: ","Запомни текст для следующих вопросов: ","Вот текст, о котором я буду спрашивать: "]
 lead=leads[variant%len(leads)]+r["context"]
 ack=["Прочитала. Какой у тебя вопрос?","Хорошо, я прочитала текст.","Готова ответить на вопрос по тексту."][variant%3]
 return [(lead,ack),(r["question"],r["answer"])]
def metric_tokens(s):
 import re
 return re.findall(r"[а-яёa-z0-9]+",s.casefold().replace("ё","е"))
def instr_score(raw,ref):
 a,b=metric_tokens(raw),metric_tokens(ref)
 n=sum((collections.Counter(a)&collections.Counter(b)).values())
 return int(a==b and bool(a)),(2*n/(len(a)+len(b)) if a and b else 0.)
@torch.no_grad()
def instruction_eval(m,tok,records,full=False):
 m.eval();report={}
 for kind in ("tydi","operation","tydi_short"):
  rows=[r for r in records if r["kind"]==("tydi" if kind=="tydi_short" else kind)]
  if not full:rows=rows[:32]
  examples=[];exact=0;f1=0.;n=0;ended=0
  for r in rows:
   q=short_prompt(r,0) if kind=="tydi_short" else instruction_prompt(r,0);a=generate(m,tok,q,limit=40)
   em,ff=instr_score(a["text"],r["answer"])
   valid=a["valid_utf8"] and a["nonempty"] and a["ended"]
   exact+=em if valid else 0;f1+=ff if valid else 0.;ended+=int(a["ended"]);n+=1
   examples.append(dict(id=r["id"],question=r["question"],prompt=q,reference=r["answer"],generated=a,exact=bool(em and valid),f1=ff if valid else 0.))
  report[kind]=dict(count=n,exact=exact,f1=f1/max(1,n),ended=ended,rows=examples)
 # Separate actual multi-turn grounding, prior model answer generated rather than supplied.
 rows=[r for r in records if r["kind"]=="tydi"][:(32 if full else 12)]
 examples=[];exact=0;f1=0.;ended=0
 for r in rows:
  d=followup_dialog(r,0);lead=d[0][0];first=generate(m,tok,lead,limit=12)
  a=generate(m,tok,r["question"],prior=[(lead,first["text"])],limit=32)
  em,ff=instr_score(a["text"],r["answer"]);valid=a["valid_utf8"] and a["nonempty"] and a["ended"]
  exact+=em if valid else 0;f1+=ff if valid else 0.;ended+=int(a["ended"])
  examples.append(dict(id=r["id"],question=r["question"],prior_prompt=lead,prior_generated=first,reference=r["answer"],generated=a,exact=bool(em and valid),f1=ff if valid else 0.))
 report["tydi_followup"]=dict(count=len(rows),exact=exact,f1=f1/max(1,len(rows)),ended=ended,rows=examples)
 return report
def main():
 p=argparse.ArgumentParser();p.add_argument("--previous",required=True);p.add_argument("--v12",required=True);p.add_argument("--v12-report",required=True);p.add_argument("--natural",required=True);p.add_argument("--sentences",required=True);p.add_argument("--instructions",required=True);p.add_argument("--out",required=True);p.add_argument("--min-seconds",type=float,default=1500);p.add_argument("--max-steps",type=int,default=40000);p.add_argument("--eval-every",type=int,default=900);p.add_argument("--threads",type=int,default=2);p.add_argument("--smoke",action="store_true");a=p.parse_args()
 if not a.smoke and (not 1200<=a.min_seconds<=1800 or not 500<=a.eval_every<=1500):raise ValueError("Production duration/validation bounds")
 if not 1<=a.max_steps<=50000 or not 1<=a.threads<=4:raise ValueError("Invalid bounds")
 torch.manual_seed(1212);torch.set_num_threads(a.threads);torch.use_deterministic_algorithms(True,warn_only=True)
 prev=Path(a.previous).resolve();out=Path(a.out).resolve()
 if prev==out or out.exists() and any(out.iterdir()):raise ValueError("Separate output directory required")
 out.mkdir(parents=True,exist_ok=True)
 for name,digest in PINS.items():
  if sha(prev/name)!=digest:raise ValueError("Source mismatch "+name)
 th=sha(prev/"tokenizer.json");tok=ByteBPE.load(prev/"tokenizer.json");enc=FastEncoder(tok)
 m=Model();anchor=Model();assert sum(z.numel() for z in m.parameters())==10105920
 for name in ("tokenizer.json","lumina10-base.pt","v1-rollback.pt","lumina10-dialog-weights.pt"):shutil.copy2(prev/name,out/name)
 old=json.loads((prev/"train-dialogues.json").read_text());old.pop("natural_human",None)
 blocked={normalized(q) for q in reserved()}
 old_prompts={normalized(q) for ds in old.values() for d in ds for q,_ in d}
 # Tree-disjoint and prompt-disjoint public human dialogue. No audit prompts train either stage.
 natural=json.loads(Path(a.natural).read_text());trees=set();prompts=set();filtered=[]
 for rec in natural:
  d=rec["dialog"];qs={normalized(q) for q,_ in d}
  if rec["tree"] in trees or qs&prompts or qs&blocked or qs&old_prompts or not encode_dialog(tok,d):continue
  if rec["split"] not in ("train","dev","audit"):raise ValueError("Bad split")
  trees.add(rec["tree"]);prompts.update(qs);filtered.append(rec)
 natural={k:[r for r in filtered if r["split"]==k] for k in ("train","dev","audit")}
 assert len(natural["train"])>=20 and len(natural["dev"])>=3 and len(natural["audit"])>=3, {k:len(v) for k,v in natural.items()}
 natural_held={normalized(q) for k in ("dev","audit") for r in natural[k] for q,_ in r["dialog"]}
 bins={k:[d for d in ds if not any(normalized(q) in blocked|natural_held for q,_ in d)] for k,ds in old.items()}
 # Existing own corpus + approved real human rows only; no V9 candidate or pair curriculum.
 bins["natural_human"]=[r["dialog"] for r in natural["train"]]
 trainrows={k:[(z,last_only(tok,d) if len(d)>1 else None) for d in ds if (z:=encode_dialog(tok,d))] for k,ds in bins.items()}
 human_role=[r for d in bins["natural_human"] if (r:=role_lm_row(tok,d))]
 atomic_json(out/"human-source-filtered.json",natural);atomic_json(out/"train-dialogues.json",bins)
 # Real sentence-only language objective; sentence IDs and complete original attribution retained.
 sentences={k:[] for k in ("train","dev","audit")};seen=set();groups={}
 banned={sentence_norm(q) for q in reserved()}|{sentence_norm(s) for k in ("dev","audit") for r in natural[k] for d in r["dialog"] for s in d}
 with open(a.sentences,encoding="utf-8") as f:
  for line in f:
   r=json.loads(line);n=sentence_norm(r["text"]);g=" ".join(n.split()[:4])
   if n in seen or n in banned:continue
   if g in groups and groups[g]!=r["split"]:raise ValueError("Tatoeba near-duplicate prefix split leak")
   groups[g]=r["split"];seen.add(n);sentences[r["split"]].append(r)
 ss={k:sentence_rows(tok,v) for k,v in sentences.items()}
 assert len(ss["train"])>=20000 and len(ss["dev"])>=600 and len(ss["audit"])>=600
 atomic_json(out/"sentence-counts.json",{k:len(v) for k,v in ss.items()})
 sentence_held={normalized(r["text"]) for k in ("dev","audit") for r in sentences[k]}
 instructions={k:[] for k in ("train","dev","audit")};seen_questions=set();tydi_groups={};operation_ids={}
 assert sha(Path(a.instructions))=="d172f1868721f0c95e6b6e4565ecfae97cbbc26e952876ba8fd68bb25385fa54"
 for line in open(a.instructions,encoding="utf-8"):
  r=json.loads(line);q=normalized(r["question"])
  if q in blocked or q in seen_questions or not encode_dialog(tok,[(instruction_prompt(r),r["answer"])]):continue
  if r["kind"]=="tydi":
   group=qa_norm(r["title"])
   if group in tydi_groups and tydi_groups[group]!=r["split"]:raise ValueError("TyDi title split leak")
   tydi_groups[group]=r["split"]
  else:
   if r["id"] in operation_ids:raise ValueError("Duplicate operation source")
   operation_ids[r["id"]]=r["split"]
  seen_questions.add(q);instructions[r["split"]].append(r)
 assert sum(r["kind"]=="tydi" for r in instructions["train"])>=650 and sum(r["kind"]=="operation" for r in instructions["train"])>=5000
 # Quarantine both previous and new instruction evaluation prompts from any dialogue training.
 instr_held={normalized(r["question"]) for k in ("dev","audit") for r in instructions[k]}
 for k,ds in bins.items():
  bins[k]=[d for d in ds if not any(normalized(q) in sentence_held|instr_held or normalized(a) in sentence_held for q,a in d)]
 trainrows={k:[(z,last_only(tok,d) if len(d)>1 else None) for d in ds if (z:=encode_dialog(tok,d))] for k,ds in bins.items()}
 human_role=[r for d in bins["natural_human"] if (r:=role_lm_row(tok,d))]
 instruction_rows={k:[r for r in instructions["train"] if r["kind"]==k] for k in ("tydi","operation")}
 atomic_json(out/"instruction-counts.json",{split:{k:sum(r["kind"]==k for r in v) for k in ("tydi","operation")} for split,v in instructions.items()})
 atomic_json(out/"train-dialogues.json",bins)
 text=collections.defaultdict(list);removed=0
 # Filter long eval prompts from language text to prevent exact leakage; short common words
 # cannot be globally excluded, but held-out full question/answer pair is never inserted.
 probes={q for q in natural_held|blocked|instr_held if len(q)>=15}
 sentence_held_long={sentence_norm(q) for q in sentence_held if len(q)>=25}
 held_prefix=collections.defaultdict(list)
 for q in sentence_held_long:held_prefix[tuple(q.split()[:2])].append(q)
 def has_held_sentence(text):
  n=" "+sentence_norm(text)+" ";w=n.split()
  for i in range(len(w)-1):
   for q in held_prefix.get((w[i],w[i+1]),()):
    if " "+q+" " in n:return True
  return False
 with (prev/"effective-corpus.jsonl").open(encoding="utf-8") as f,(out/"effective-corpus.jsonl").open("w",encoding="utf-8") as dst:
  for line in f:
   d=json.loads(line)
   if d["split"]=="train":
    norm=normalized(d["text"])
    if any(q in norm for q in probes) or has_held_sentence(d["text"]):removed+=1;continue
   text[(d["v6_source_group"],d["split"])].append(d["text"]);dst.write(line)
 pools={k:FlexibleSpans(v,enc) for k,v in text.items()}
 oe=[pools[("old","validation")].batch(random.Random(740+i),4,128) for i in range(24)]
 ne=[pools[("fresh","validation")].batch(random.Random(741+i),4,128) for i in range(24)]
 de=[dialog_batch([x for d in VAL6+VAL8+VAL9 if (x:=encode_dialog(tok,d))],random.Random(861+i),4) for i in range(24)]
 dev_pairs=pair_rows(DEV_PAIR,189,1);audit_pairs=pair_rows(AUDIT_PAIR,190,1)
 def dev():
  return dict(weights_sha=model_hash(m),fresh_dev=evaluate(m,tok,DEV9),v8_dev=evaluate(m,tok,DEV8),v6_dev=evaluate(m,tok,DEV6),new20_dev=evaluate(m,tok,FRESH20_DEV),known=known_probes(m,tok),pair_dev=pair_eval(m,tok,dev_pairs),dialog_nll=score(m,de),old_text_nll=score(m,oe),fresh_text_nll=score(m,ne),natural_dev=natural_eval(m,tok,natural["dev"]),sentence_dev=sentence_eval(m,tok,sentences["dev"],ss["dev"]),instruction_dev=instruction_eval(m,tok,instructions["dev"]))
 def audit():
  return dict(**dev(),fresh_audit=evaluate(m,tok,AUDIT9),v8_audit=evaluate(m,tok,AUDIT8),new20_audit=evaluate(m,tok,FRESH20_AUDIT),pair_audit=pair_eval(m,tok,audit_pairs),prior=full_eval(m,tok,de,oe,ne),natural_audit=natural_eval(m,tok,natural["audit"]),sentence_audit=sentence_eval(m,tok,sentences["audit"],ss["audit"]),instruction_audit=instruction_eval(m,tok,instructions["audit"],True))
 ck=load_previous(prev/"lumina10-dialog-weights.pt",th,"dialog");m.load_state_dict(ck["weights"]);anchor.load_state_dict(ck["weights"]);assert model_hash(m)==V6_HASH;start_steps=ck["steps"];del ck
 anchor.eval();anchor.requires_grad_(False)
 base6=audit() if not a.smoke else dev()
 atomic_json(out/"baseline-v6.json",base6)
 ck=load_previous(prev/"candidate-dialog.pt",th,"dialog");m.load_state_dict(ck["weights"]);assert model_hash(m)==V11_HASH;start_steps=ck["steps"];del ck
 base11=audit() if not a.smoke else dev()
 atomic_json(out/"baseline-v11.json",base11)
 print("V13_BASELINE",json.dumps(dict(v6_instruction={k:{x:y for x,y in v.items() if x!="rows"} for k,v in base6["instruction_dev"].items()},v11_instruction={k:{x:y for x,y in v.items() if x!="rows"} for k,v in base11["instruction_dev"].items()}),ensure_ascii=False),flush=True)
 # V12 diagnostic is provenance-pinned by verified raw artifact and exact report tensor hash.
 prior12=json.loads(Path(a.v12_report).read_text())
 assert prior12["diagnostic_dev_step"]==10000 and prior12["added_steps"]==10320 and prior12["diagnostic"]["weights_sha"]=="39af77a73420b85e2f192aa2b5221bc0a533db63d3ac490744d32e141103884e"
 assert sha(Path(a.v12))=="af0061e8eea6feaefb82efbc026ab8ee087e407848abf95a0e4f159834738a70"
 ck=load_previous(Path(a.v12),th,"dialog");m.load_state_dict(ck["weights"]);assert model_hash(m)==prior12["diagnostic"]["weights_sha"];start_steps=ck["steps"];del ck
 base12=audit() if not a.smoke else dev()
 atomic_json(out/"baseline-v12.json",base12)
 # All own weights only; paired contrast teaches source-conditioned selection, not runtime rules.
 opt=torch.optim.AdamW(m.parameters(),lr=1.05e-5)
 trainable=sum(z.numel() for z in m.parameters() if z.requires_grad)
 oldweights={"address":15,"social":20,"identity":15,"context":10,"facts":13,"human":10,"uncertainty":8,"math":4,"new_followup":5}
 available={k:v for k,v in oldweights.items() if k in trainrows and trainrows[k]}
 def choose(k,prefer_last):
  rr=[]
  for _ in range(4):
   row,last=r.choice(trainrows[k]);rr.append(last if last and r.random()<prefer_last else row)
  return collate(rr)
 r=random.Random(1212);active=0;step=0;counts=collections.Counter();best=None;rank=None;curve=[];diagnostic_rank=None;diagnostic_step=None
 def meta():return dict(phase="dialog",steps=start_steps+step,tokens=sum(counts.values()),tokenizer_sha256=th,source_v6_dialog_sha=V6_HASH,source_v11_dialog_sha=V11_HASH,source_v12_dialog_sha=prior12["diagnostic"]["weights_sha"],actual_optimizer_seconds=active)
 while step<a.max_steps and active<a.min_seconds:
  m.train();t=time.monotonic();opt.zero_grad(set_to_none=True)
  for g in opt.param_groups:g["lr"]=1.05e-5*(.5+.5*max(0.,1-active/max(1,a.min_seconds)))
  cycle=step%20
  # Larger answer-only groundings and extraction tasks; keep grammar replay and V6 role anchor.
  human_exhausted=(counts["human_rows"]>=len(natural["train"])*25)
  if cycle in (0,7,14):
   x,y=collate([r.choice(ss["train"]) for _ in range(8)]);l=loss(m,x,y);cat="human_sentence_lm"
  elif cycle in (4,13) or (human_exhausted and cycle==18):
   x,y=pools[(r.choice(["old","fresh"]),"train")].batch(r,4,128);l=loss(m,x,y);cat="long_language_replay"
  elif cycle==18:
   x,y,w=role_batch(human_role,r,4);l=role_loss(m,x,y,w);cat="human_role_lm"
  elif cycle in (1,5,10,16):
   ex=[]
   while len(ex)<4:
    rec=r.choice(instruction_rows["tydi"]);bad=r.choice(instruction_rows["tydi"])["answer"]
    if metric_tokens(bad)==metric_tokens(rec["answer"]) or bad.casefold() in rec["context"].casefold():continue
    q=short_prompt(rec,r.randrange(3))
    if cycle==16:q=instruction_prompt(rec,r.randrange(3))
    if encode_dialog(tok,[(q,rec["answer"])]) and encode_dialog(tok,[(q,bad)]):ex.append((q,rec["answer"],bad))
   l,x,y=contrast_loss(m,tok,ex);cat="grounded_preference"
  elif cycle in (2,6,9,12,17):
   kind="operation"
   rr=[]
   while len(rr)<4:
    rec=r.choice(instruction_rows[kind]);variant=r.randrange(3)
    if kind=="tydi" and r.random()<.30:row=last_only(tok,followup_dialog(rec,variant))
    else:row=encode_dialog(tok,[(instruction_prompt(rec,variant),rec["answer"])])
    if row:rr.append(row)
   x,y=collate(rr);l=answer_loss(m,x,y);cat="instruction_"+kind
  elif cycle in (3,15):
   pool=[(k,q,a) for k in ("social","identity","facts","uncertainty","human") for d in bins.get(k,[]) if len(d)==1 for q,a in d]
   ex=[]
   while len(ex)<4:
    k,q,pos=r.choice(pool);kk,_,neg=r.choice(pool)
    if k==kk or metric_tokens(pos)==metric_tokens(neg) or not encode_dialog(tok,[(q,pos)]) or not encode_dialog(tok,[(q,neg)]):continue
    ex.append((q,pos,neg))
   lc,x,y=contrast_loss(m,tok,ex)
   rr=collate([encode_dialog(tok,[(q,pos)]) for q,pos,neg in ex]);l=.5*lc+.5*strong_anchor(m,anchor,*rr);cat="anchored_conversation_preference"
  else:
   k=r.choices(list(available),weights=list(available.values()),k=1)[0];x,y=choose(k,.5);l=strong_anchor(m,anchor,x,y);cat="anchored_"+k
  l.backward();torch.nn.utils.clip_grad_norm_([z for z in m.parameters() if z.requires_grad],1,error_if_nonfinite=True);opt.step()
  active+=time.monotonic()-t;step+=1;counts[cat]+=int((y!=PAD).sum())
  if cat=="human_role_lm":counts["human_rows"]+=4
  if step%100==0:print("V13 OPTIMIZER",step,"seconds",round(active,2),"loss",round(float(l.detach()),4),flush=True)
  if step%a.eval_every==0 or active>=a.min_seconds or step>=a.max_steps or a.smoke:
   now=dev();pd=now["pair_dev"]
   checks=dict(instruction_gain=now["instruction_dev"]["tydi"]["f1"]>base12["instruction_dev"]["tydi"]["f1"]+.01 and now["instruction_dev"]["operation"]["f1"]>=base12["instruction_dev"]["operation"]["f1"]-.03 and now["instruction_dev"]["tydi_short"]["f1"]>base12["instruction_dev"]["tydi_short"]["f1"]+.01,grammar_preserve=now["sentence_dev"]["nll"]<=base11["sentence_dev"]["nll"]+.20,human_nonregress=now["natural_dev"]["dialog_nll"]<=base6["natural_dev"]["dialog_nll"]+.08,
      preserve_v6=devset(base6["v6_dev"])<=devset(now["v6_dev"]),preserve_known=known_set(base6["known"])<=known_set(now["known"]),
      v9_no_regress=now["fresh_dev"]["passed"]>=base6["fresh_dev"]["passed"],v8_no_regress=now["v8_dev"]["passed"]>=base6["v8_dev"]["passed"],
      pair_floor=pd["correct_rankings"]>=base6["pair_dev"]["correct_rankings"],new20_floor=now["new20_dev"]["passed"]>=base6["new20_dev"]["passed"],
      dialog=now["dialog_nll"]<=base6["dialog_nll"]+.12,old_text=now["old_text_nll"]<=base6["old_text_nll"]+.15,fresh_text=now["fresh_text_nll"]<=base6["fresh_text_nll"]+.15)
   now.update(step=step,actual_optimizer_seconds=active,eligible=all(checks.values()),checks=checks);curve.append(now)
   atomic_json(out/"intermediate.json",curve);print("V13_DEV",json.dumps(dict(step=step,actual_optimizer_seconds=active,eligible=now["eligible"],checks=checks,instruction={k:{x:y for x,y in v.items() if x!="rows"} for k,v in now["instruction_dev"].items()},sentence_nll=now["sentence_dev"]["nll"]),ensure_ascii=False),flush=True)
   checkpoint(out/"last-dialog.pt",m,opt,meta())
   key=(now["fresh_dev"]["passed"]+now["v8_dev"]["passed"]+now["new20_dev"]["passed"],now["v6_dev"]["passed"],sum(now["instruction_dev"][k]["f1"] for k in ("tydi","operation")),-now["sentence_dev"]["nll"],-now["natural_dev"]["dialog_nll"])
   diag=(sum(checks.values()),*key)
   if diagnostic_rank is None or diag>diagnostic_rank:
    diagnostic_rank=diag;diagnostic_step=step;checkpoint(out/"diagnostic-dev.pt",m,opt,meta())
   if now["eligible"] and (rank is None or key>rank):
    rank=key;best=step;checkpoint(out/"candidate-dialog.pt",m,opt,meta())
   if a.smoke:break
 candidate=None;diagnostic=None;checks=None;decision="V6 retained: V13 has no eligible development checkpoint"
 if not a.smoke:
  def suite(rec):
   p=rec["prior"];v5=p["prior_safety"];v4=v5["prior_safety"];old=v4["old_safety"]
   return dict(v6=p["fresh_audit"]["passed"],v5=v5["fresh_audit"]["passed"],v4=v4["fresh_audit"]["passed"],frozen=old["frozen"]["passed"],original=old["original"]["passed"])
  if diagnostic_step:
   ck=load_previous(out/"diagnostic-dev.pt",th,"dialog");m.load_state_dict(ck["weights"]);del ck;diagnostic=audit()
  if best:
   ck=load_previous(out/"candidate-dialog.pt",th,"dialog");m.load_state_dict(ck["weights"]);candidate=diagnostic if best==diagnostic_step and diagnostic is not None else audit()
   s6,sn=map(suite,[base6,candidate]);checks={k:sn[k]>=s6[k] for k in sn}
   checks.update(instruction_gain=candidate["instruction_audit"]["tydi"]["f1"]>base12["instruction_audit"]["tydi"]["f1"]+.02 and candidate["instruction_audit"]["operation"]["f1"]>=base12["instruction_audit"]["operation"]["f1"]-.03 and candidate["instruction_audit"]["tydi_short"]["f1"]>base12["instruction_audit"]["tydi_short"]["f1"]+.02,grammar_preserve=candidate["sentence_audit"]["nll"]<=base11["sentence_audit"]["nll"]+.20,human_nonregress=candidate["natural_audit"]["dialog_nll"]<=base6["natural_audit"]["dialog_nll"]+.08,
    new_free_gain=candidate["fresh_audit"]["passed"]+candidate["v8_audit"]["passed"]+candidate["new20_audit"]["passed"]>base6["fresh_audit"]["passed"]+base6["v8_audit"]["passed"]+base6["new20_audit"]["passed"],
    all_free_nonregress=all(candidate[k]["passed"]>=base6[k]["passed"] for k in ("fresh_audit","v8_audit","new20_audit")),
    pair_preserve=candidate["pair_audit"]["correct_rankings"]>=base6["pair_audit"]["correct_rankings"],
    preserve_v6_audit_examples=devset(base6["prior"]["fresh_audit"])<=devset(candidate["prior"]["fresh_audit"]),actual_20m=active>=1200)
   decision="V6 retained: V13 final audit rejected candidate"
   if all(checks.values()):
    torch.save({k:v for k,v in ck.items() if k!="optimizer"},out/"lumina10-dialog-weights.pt");decision="V13 accepted for manual semantic review; no automatic deployment"
 report=dict(model="Own Lumina V13 contrastive grounding; short passage audit is oracle-assisted and separate",parameters=10105920,trainable_parameters=trainable,source_v6=V6_HASH,source_v11=V11_HASH,source_v12=prior12["diagnostic"]["weights_sha"],actual_optimizer_seconds=active,actual_optimizer_minutes=active/60,added_steps=step,token_counts={k:v for k,v in counts.items() if k!="human_rows"},human_row_exposures=counts["human_rows"],human_exposure_cap=len(natural["train"])*25,bins={k:len(v) for k,v in bins.items()},human_tree_counts={k:len(v) for k,v in natural.items()},natural_source_sha256=sha(Path(a.natural)),sentence_source_sha256=sha(Path(a.sentences)),sentence_counts={k:len(v) for k,v in ss.items()},instruction_source_sha256=sha(Path(a.instructions)),instruction_counts={split:{k:sum(r["kind"]==k for r in v) for k in ("tydi","operation")} for split,v in instructions.items()},removed_text_records=removed,selected_dev_step=best,diagnostic_dev_step=diagnostic_step,baseline_v6=base6,baseline_v11=base11,baseline_v12=base12,candidate=candidate,diagnostic=diagnostic,final_gate=checks,decision=decision,serving_file_sha=sha(out/"lumina10-dialog-weights.pt"),smoke=a.smoke)
 atomic_json(out/"report.json",report)
 def summary(r):
  if not r:return None
  return dict(free={k:r[k]["passed"] for k in ("fresh_dev","fresh_audit","v8_audit","new20_audit","v6_dev") if k in r},pair_audit=r.get("pair_audit",{}).get("correct_rankings"),sentence_audit=r.get("sentence_audit",{}).get("nll"),natural_audit=r.get("natural_audit",{}).get("dialog_nll"),instruction_audit={k:{x:y for x,y in v.items() if x!="rows"} for k,v in r.get("instruction_audit",{}).items()})
 print("V13_FINAL_SUMMARY",json.dumps(dict(actual_optimizer_minutes=active/60,added_steps=step,selected_dev_step=best,diagnostic_dev_step=diagnostic_step,decision=decision,final_gate=checks,baseline_v6=summary(base6),baseline_v11=summary(base11),baseline_v12=summary(base12),candidate=summary(candidate),diagnostic=summary(diagnostic)),ensure_ascii=False),flush=True)
if __name__=="__main__":main()
