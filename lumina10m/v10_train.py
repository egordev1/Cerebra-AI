"""V10: cautious language-preserving SFT of own V6 on licensed human Russian messages.
No foreign pretraining, no synthetic pair-ranking objective, no inference-time rules."""
import argparse,collections,json,math,random,shutil,time
from pathlib import Path
import torch
from torch.nn import functional as F
from .model import Model,CONFIG
from .tokenizer import ByteBPE,PAD
from .train import sha,model_hash,encode_dialog,dialog_batch,score,checkpoint,loss,generate
from .continue_training import atomic_json,last_only,collate,load_previous
from .v3_finetune import known_probes,known_set
from .v4_train import FastEncoder
from .v6_train import FlexibleSpans,answer_loss,role_lm_row,role_batch,role_loss,fresh as evaluate,full_eval,devset
from .v6_data import DEV as DEV6,VAL as VAL6
from .v8_train import pair_eval
from .v8_data import DEV_PAIR,AUDIT_PAIR,DEV as DEV8,AUDIT as AUDIT8,VAL as VAL8,pair_rows
from .v9_train import PINS,V8_HASH,V6_HASH
from .v9_data import DEV9,AUDIT9,VAL9,FRESH20_DEV,FRESH20_AUDIT,reserved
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
def main():
 p=argparse.ArgumentParser();p.add_argument("--previous",required=True);p.add_argument("--natural",required=True);p.add_argument("--out",required=True);p.add_argument("--min-seconds",type=float,default=1200);p.add_argument("--max-steps",type=int,default=24000);p.add_argument("--eval-every",type=int,default=900);p.add_argument("--threads",type=int,default=2);p.add_argument("--smoke",action="store_true");a=p.parse_args()
 if not a.smoke and (not 1200<=a.min_seconds<=1500 or not 500<=a.eval_every<=1500):raise ValueError("Production duration/validation bounds")
 if not 1<=a.max_steps<=30000 or not 1<=a.threads<=4:raise ValueError("Invalid bounds")
 torch.manual_seed(1010);torch.set_num_threads(a.threads);torch.use_deterministic_algorithms(True,warn_only=True)
 prev=Path(a.previous).resolve();out=Path(a.out).resolve()
 if prev==out or out.exists() and any(out.iterdir()):raise ValueError("Separate output directory required")
 out.mkdir(parents=True,exist_ok=True)
 for name,digest in PINS.items():
  if sha(prev/name)!=digest:raise ValueError("Source mismatch "+name)
 th=sha(prev/"tokenizer.json");tok=ByteBPE.load(prev/"tokenizer.json");enc=FastEncoder(tok)
 m=Model();anchor=Model();assert sum(z.numel() for z in m.parameters())==10105920
 for name in ("tokenizer.json","lumina10-base.pt","v1-rollback.pt","lumina10-dialog-weights.pt"):shutil.copy2(prev/name,out/name)
 old=json.loads((prev/"train-dialogues.json").read_text())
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
 text=collections.defaultdict(list);removed=0
 # Filter long eval prompts from language text to prevent exact leakage; short common words
 # cannot be globally excluded, but held-out full question/answer pair is never inserted.
 probes={q for q in natural_held|blocked if len(q)>=15}
 with (prev/"effective-corpus.jsonl").open(encoding="utf-8") as f,(out/"effective-corpus.jsonl").open("w",encoding="utf-8") as dst:
  for line in f:
   d=json.loads(line)
   if d["split"]=="train":
    norm=normalized(d["text"])
    if any(q in norm for q in probes):removed+=1;continue
   text[(d["v6_source_group"],d["split"])].append(d["text"]);dst.write(line)
 pools={k:FlexibleSpans(v,enc) for k,v in text.items()}
 oe=[pools[("old","validation")].batch(random.Random(740+i),4,128) for i in range(24)]
 ne=[pools[("fresh","validation")].batch(random.Random(741+i),4,128) for i in range(24)]
 de=[dialog_batch([x for d in VAL6+VAL8+VAL9 if (x:=encode_dialog(tok,d))],random.Random(861+i),4) for i in range(24)]
 dev_pairs=pair_rows(DEV_PAIR,189,1);audit_pairs=pair_rows(AUDIT_PAIR,190,1)
 def dev():
  return dict(weights_sha=model_hash(m),fresh_dev=evaluate(m,tok,DEV9),v8_dev=evaluate(m,tok,DEV8),v6_dev=evaluate(m,tok,DEV6),new20_dev=evaluate(m,tok,FRESH20_DEV),known=known_probes(m,tok),pair_dev=pair_eval(m,tok,dev_pairs),dialog_nll=score(m,de),old_text_nll=score(m,oe),fresh_text_nll=score(m,ne),natural_dev=natural_eval(m,tok,natural["dev"]))
 def audit():
  return dict(**dev(),fresh_audit=evaluate(m,tok,AUDIT9),v8_audit=evaluate(m,tok,AUDIT8),new20_audit=evaluate(m,tok,FRESH20_AUDIT),pair_audit=pair_eval(m,tok,audit_pairs),prior=full_eval(m,tok,de,oe,ne),natural_audit=natural_eval(m,tok,natural["audit"]))
 ck=load_previous(prev/"lumina10-dialog-weights.pt",th,"dialog");m.load_state_dict(ck["weights"]);anchor.load_state_dict(ck["weights"]);assert model_hash(m)==V6_HASH;start_steps=ck["steps"];del ck
 anchor.eval();anchor.requires_grad_(False)
 base6=audit() if not a.smoke else dev()
 atomic_json(out/"baseline-v6.json",base6)
 print("V10_BASELINE",json.dumps(base6,ensure_ascii=False),flush=True)
 # Conservative: freeze lower linguistic representations; upper three transformer blocks,
 # final layer norm and output head learn. This is actual weight training, not a rules layer.
 for z in m.embed.parameters():z.requires_grad_(False)
 for z in m.pos.parameters():z.requires_grad_(False)
 for block in list(m.blocks)[:4]:block.requires_grad_(False)
 opt=torch.optim.AdamW([z for z in m.parameters() if z.requires_grad],lr=6e-6)
 trainable=sum(z.numel() for z in m.parameters() if z.requires_grad)
 oldweights={"address":15,"social":20,"identity":15,"context":10,"facts":13,"human":10,"uncertainty":8,"math":4,"new_followup":5}
 available={k:v for k,v in oldweights.items() if k in trainrows and trainrows[k]}
 def choose(k,prefer_last):
  rr=[]
  for _ in range(4):
   row,last=r.choice(trainrows[k]);rr.append(last if last and r.random()<prefer_last else row)
  return collate(rr)
 r=random.Random(1010);active=0;step=0;counts=collections.Counter();best=None;rank=None;curve=[];diagnostic_rank=None;diagnostic_step=None
 def meta():return dict(phase="dialog",steps=start_steps+step,tokens=sum(counts.values()),tokenizer_sha256=th,source_v6_dialog_sha=V6_HASH,actual_optimizer_seconds=active)
 while step<a.max_steps and active<a.min_seconds:
  m.train();t=time.monotonic();opt.zero_grad(set_to_none=True)
  for g in opt.param_groups:g["lr"]=6e-6*(.5+.5*max(0.,1-active/max(1,a.min_seconds)))
  cycle=step%20
  human_exhausted=(counts["human_rows"]>=len(natural["train"])*40)
  if cycle in (0,3,7,10,13,17,19) or (human_exhausted and cycle in (1,9,15,5,11,18)):
   x,y=pools[(r.choice(["old","fresh"]),"train")].batch(r,4,128);l=loss(m,x,y);cat="language_replay"
  elif cycle in (1,9,15):
   x,y,w=role_batch(human_role,r,4);l=role_loss(m,x,y,w);cat="human_role_lm"
  elif cycle in (5,11,18):
   x,y=choose("natural_human",.5);l=answer_loss(m,x,y);cat="human_answer"
  else:
   k=r.choices(list(available),weights=list(available.values()),k=1)[0];x,y=choose(k,.5);l=strong_anchor(m,anchor,x,y);cat="anchored_"+k
  l.backward();torch.nn.utils.clip_grad_norm_([z for z in m.parameters() if z.requires_grad],1,error_if_nonfinite=True);opt.step()
  active+=time.monotonic()-t;step+=1;counts[cat]+=int((y!=PAD).sum())
  if cat in ("human_role_lm","human_answer"):counts["human_rows"]+=4
  if step%100==0:print("V10 OPTIMIZER",step,"seconds",round(active,2),"loss",round(float(l.detach()),4),flush=True)
  if step%a.eval_every==0 or active>=a.min_seconds or step>=a.max_steps or a.smoke:
   now=dev();pd=now["pair_dev"]
   checks=dict(human_gain=now["natural_dev"]["dialog_nll"]<base6["natural_dev"]["dialog_nll"]-.02,
      preserve_v6=devset(base6["v6_dev"])<=devset(now["v6_dev"]),preserve_known=known_set(base6["known"])<=known_set(now["known"]),
      v9_no_regress=now["fresh_dev"]["passed"]>=base6["fresh_dev"]["passed"],v8_no_regress=now["v8_dev"]["passed"]>=base6["v8_dev"]["passed"],
      pair_floor=pd["correct_rankings"]>=base6["pair_dev"]["correct_rankings"],new20_floor=now["new20_dev"]["passed"]>=base6["new20_dev"]["passed"],
      dialog=now["dialog_nll"]<=base6["dialog_nll"]+.12,old_text=now["old_text_nll"]<=base6["old_text_nll"]+.15,fresh_text=now["fresh_text_nll"]<=base6["fresh_text_nll"]+.15)
   now.update(step=step,actual_optimizer_seconds=active,eligible=all(checks.values()),checks=checks);curve.append(now)
   atomic_json(out/"intermediate.json",curve);print("V10_DEV",json.dumps(now,ensure_ascii=False),flush=True)
   checkpoint(out/"last-dialog.pt",m,opt,meta())
   key=(now["fresh_dev"]["passed"]+now["v8_dev"]["passed"]+now["new20_dev"]["passed"],now["v6_dev"]["passed"],-now["natural_dev"]["dialog_nll"],-now["dialog_nll"])
   diag=(sum(checks.values()),*key)
   if diagnostic_rank is None or diag>diagnostic_rank:
    diagnostic_rank=diag;diagnostic_step=step;checkpoint(out/"diagnostic-dev.pt",m,opt,meta())
   if now["eligible"] and (rank is None or key>rank):
    rank=key;best=step;checkpoint(out/"candidate-dialog.pt",m,opt,meta())
   if a.smoke:break
 candidate=None;diagnostic=None;checks=None;decision="V6 retained: V10 has no eligible development checkpoint"
 if not a.smoke:
  def suite(rec):
   p=rec["prior"];v5=p["prior_safety"];v4=v5["prior_safety"];old=v4["old_safety"]
   return dict(v6=p["fresh_audit"]["passed"],v5=v5["fresh_audit"]["passed"],v4=v4["fresh_audit"]["passed"],frozen=old["frozen"]["passed"],original=old["original"]["passed"])
  if diagnostic_step:
   ck=load_previous(out/"diagnostic-dev.pt",th,"dialog");m.load_state_dict(ck["weights"]);del ck;diagnostic=audit()
  if best:
   ck=load_previous(out/"candidate-dialog.pt",th,"dialog");m.load_state_dict(ck["weights"]);candidate=audit()
   s6,sn=map(suite,[base6,candidate]);checks={k:sn[k]>=s6[k] for k in sn}
   checks.update(human_gain=candidate["natural_audit"]["dialog_nll"]<base6["natural_audit"]["dialog_nll"]-.02,
    new_free_gain=candidate["fresh_audit"]["passed"]+candidate["v8_audit"]["passed"]+candidate["new20_audit"]["passed"]>base6["fresh_audit"]["passed"]+base6["v8_audit"]["passed"]+base6["new20_audit"]["passed"],
    all_free_nonregress=all(candidate[k]["passed"]>=base6[k]["passed"] for k in ("fresh_audit","v8_audit","new20_audit")),
    pair_preserve=candidate["pair_audit"]["correct_rankings"]>=base6["pair_audit"]["correct_rankings"],
    preserve_v6_audit_examples=devset(base6["prior"]["fresh_audit"])<=devset(candidate["prior"]["fresh_audit"]),actual_20m=active>=1200)
   decision="V6 retained: V10 final audit rejected candidate"
   if all(checks.values()):
    torch.save({k:v for k,v in ck.items() if k!="optimizer"},out/"lumina10-dialog-weights.pt");decision="V10 accepted for manual semantic review; no automatic deployment"
 report=dict(model="Own Lumina V10 human dialogue conservative SFT",parameters=10105920,trainable_parameters=trainable,source_v6=V6_HASH,actual_optimizer_seconds=active,actual_optimizer_minutes=active/60,added_steps=step,token_counts={k:v for k,v in counts.items() if k!="human_rows"},human_row_exposures=counts["human_rows"],human_exposure_cap=len(natural["train"])*40,bins={k:len(v) for k,v in bins.items()},human_tree_counts={k:len(v) for k,v in natural.items()},natural_source_sha256=sha(Path(a.natural)),removed_text_records=removed,selected_dev_step=best,diagnostic_dev_step=diagnostic_step,baseline_v6=base6,candidate=candidate,diagnostic=diagnostic,final_gate=checks,decision=decision,serving_file_sha=sha(out/"lumina10-dialog-weights.pt"),smoke=a.smoke)
 atomic_json(out/"report.json",report);print("V10_FINAL_REPORT",json.dumps(report,ensure_ascii=False),flush=True)
if __name__=="__main__":main()
