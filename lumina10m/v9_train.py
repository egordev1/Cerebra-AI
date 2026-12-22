"""Own V8 -> V9. V8 is rejected candidate, not deployed; V6 is independent safety anchor."""
import argparse,collections,json,math,random,shutil,time
from pathlib import Path
import torch
from torch.nn import functional as F
from .model import Model,CONFIG
from .tokenizer import ByteBPE,PAD
from .train import sha,model_hash,encode_dialog,dialog_batch,score,checkpoint,loss
from .continue_training import atomic_json,last_only,collate,load_previous
from .v3_finetune import known_probes,known_set,EXPECTED_DIALOG_HASH
from .v4_train import FastEncoder
from .v6_train import FlexibleSpans,answer_loss,role_lm_row,role_batch,role_loss,fresh as evaluate,full_eval,devset
from .v6_data import DEV as DEV6,VAL as VAL6
from .v8_train import pair_batch,pair_loss,pair_eval,anchor_loss
from .v8_data import DEV_PAIR,AUDIT_PAIR,DEV as DEV8,AUDIT as AUDIT8,VAL as VAL8,pair_rows
from .v9_data import DEV9,AUDIT9,VAL9,FRESH20_DEV,FRESH20_AUDIT,reserved,curriculum
from .heldout import normalized
PINS={
"candidate-dialog.pt":"59dcabc97d31f7cb9c21a81e85d56e2f46d3d07126379b4d70bab17d6fed19fe",
"lumina10-dialog-weights.pt":"79c6d8b41aca5a0f764a4cdb3952898c6e56fa4d672925c5c802b8f6376ee80b",
"v1-rollback.pt":"691ddaf275c18b58102a4ea022353d8788e62b567e79d8a7c7be919d227edeb8",
"lumina10-base.pt":"0432d29b1417d085c9ed60a72277eb38fd2368a19ae2a2b539f2951e5c7bc27d",
"tokenizer.json":"42534fbbef1620b2c1ebc1e31608463c6315d3be192ab0bbb0ff65638481517a",
"train-dialogues.json":"b2e65a2c9b48bc5a9df467f22eea10db5a53521f12cf3036711a6a74d31cb404",
"train-counterfactuals.json":"6c8531e3c07df27087b495fca7e731f4adc2f1af53cd61606a9c56737fc2863f",
"effective-corpus.jsonl":"d9cde5e6ff6942b91b3723e8d4047d24121a4fe95d68ea1ec49ce37a9ab722d9"
}
V8_HASH="d2bafe9120a81707345e2df06c637dfa926d206c27b43e558c590be3ba1ad98d"
V6_HASH="efc8838c876c380999a34ca2bfb74dbcd587029eb2cb3578578800c85440075c"
def main():
 p=argparse.ArgumentParser();p.add_argument("--previous",required=True);p.add_argument("--out",required=True);p.add_argument("--min-seconds",type=float,default=1200);p.add_argument("--max-steps",type=int,default=22000);p.add_argument("--eval-every",type=int,default=800);p.add_argument("--batch",type=int,default=4);p.add_argument("--threads",type=int,default=2);p.add_argument("--smoke",action="store_true");a=p.parse_args()
 if not a.smoke and (not 1200<=a.min_seconds<=1500 or not 400<=a.eval_every<=1200):raise ValueError("Production duration/validation bounds")
 if not 1<=a.max_steps<=24000 or a.batch!=4 or not 1<=a.threads<=4:raise ValueError("Invalid bounds")
 torch.manual_seed(909);torch.set_num_threads(a.threads);torch.use_deterministic_algorithms(True,warn_only=True)
 prev=Path(a.previous).resolve();out=Path(a.out).resolve()
 if prev==out or out.exists() and any(out.iterdir()):raise ValueError("Separate output directory required")
 out.mkdir(parents=True,exist_ok=True)
 for name,digest in PINS.items():
  if sha(prev/name)!=digest:raise ValueError("Source mismatch "+name)
 th=sha(prev/"tokenizer.json");tok=ByteBPE.load(prev/"tokenizer.json");enc=FastEncoder(tok)
 m=Model();anchor=Model();assert sum(z.numel() for z in m.parameters())==10105920
 for name in ("tokenizer.json","lumina10-base.pt","v1-rollback.pt"):shutil.copy2(prev/name,out/name)
 # Anchor stays the exact deployed V6, not rejected V8.
 shutil.copy2(prev/"lumina10-dialog-weights.pt",out/"lumina10-dialog-weights.pt")
 blocked={normalized(q) for q in reserved()};oldbins=json.loads((prev/"train-dialogues.json").read_text())
 origpairs=json.loads((prev/"train-counterfactuals.json").read_text())
 newbins,newpairs=curriculum()
 def safe(d):return not any(normalized(q) in blocked for q,_ in d)
 bins={k:[d for d in ds if safe(d)] for k,ds in oldbins.items()}
 bins.update({k:[d for d in ds if safe(d)] for k,ds in newbins.items()})
 pairs=[(x,y) for x,y in origpairs if safe(x) and safe(y)]
 newpairs=[(x,y) for x,y in newpairs if safe(x) and safe(y)]
 assert all(len(bins[k])>=20 for k in ("v9_task","v9_social","v9_context")) and len(newpairs)>=30 and len(pairs)>=400
 trainrows={k:[(z,last_only(tok,d) if len(d)>1 else None) for d in ds if (z:=encode_dialog(tok,d))] for k,ds in bins.items()}
 rolerows=[r for k in ("v9_task","v9_social","v9_context") for d in bins[k] if (r:=role_lm_row(tok,d))]
 assert len(rolerows)>100
 atomic_json(out/"train-dialogues.json",bins);atomic_json(out/"train-counterfactuals.json",pairs+newpairs)
 freshq={normalized(s) for _,q,prior,_ in DEV9+AUDIT9+FRESH20_DEV+FRESH20_AUDIT for s in (q,prior) if s}
 assert not freshq & {normalized(q) for ds in oldbins.values() for d in ds for q,_ in d}
 text=collections.defaultdict(list);removed=0
 with (prev/"effective-corpus.jsonl").open(encoding="utf-8") as f,(out/"effective-corpus.jsonl").open("w",encoding="utf-8") as dst:
  for line in f:
   d=json.loads(line)
   if d["split"]=="train" and any(q in normalized(d["text"]) for q in freshq):removed+=1;continue
   text[(d["v6_source_group"],d["split"])].append(d["text"]);dst.write(line)
 pools={k:FlexibleSpans(v,enc) for k,v in text.items()}
 oe=[pools[("old","validation")].batch(random.Random(740+i),a.batch,128) for i in range(24)]
 ne=[pools[("fresh","validation")].batch(random.Random(741+i),a.batch,128) for i in range(24)]
 de=[dialog_batch([x for d in VAL6+VAL8+VAL9 if (x:=encode_dialog(tok,d))],random.Random(861+i),a.batch) for i in range(24)]
 dev_pairs=pair_rows(DEV_PAIR,189,1);audit_pairs=pair_rows(AUDIT_PAIR,190,1)
 def dev():
  return dict(weights_sha=model_hash(m),fresh_dev=evaluate(m,tok,DEV9),v8_dev=evaluate(m,tok,DEV8),v6_dev=evaluate(m,tok,DEV6),new20_dev=evaluate(m,tok,FRESH20_DEV),known=known_probes(m,tok),pair_dev=pair_eval(m,tok,dev_pairs),dialog_nll=score(m,de),old_text_nll=score(m,oe),fresh_text_nll=score(m,ne))
 def audit():
  return dict(**dev(),fresh_audit=evaluate(m,tok,AUDIT9),v8_audit=evaluate(m,tok,AUDIT8),new20_audit=evaluate(m,tok,FRESH20_AUDIT),pair_audit=pair_eval(m,tok,audit_pairs),prior=full_eval(m,tok,de,oe,ne))
 ck=load_previous(prev/"lumina10-dialog-weights.pt",th,"dialog");m.load_state_dict(ck["weights"]);anchor.load_state_dict(ck["weights"]);assert model_hash(m)==V6_HASH;del ck
 anchor.eval();anchor.requires_grad_(False)
 base6=audit() if not a.smoke else dev()
 ck=load_previous(prev/"candidate-dialog.pt",th,"dialog");m.load_state_dict(ck["weights"]);assert model_hash(m)==V8_HASH;start_steps=ck["steps"];del ck
 base8=audit() if not a.smoke else dev()
 atomic_json(out/"baseline-v6.json",base6);atomic_json(out/"baseline-v8.json",base8)
 print("V9_BASELINE",json.dumps(dict(v6=base6,v8=base8),ensure_ascii=False),flush=True)
 # More broad language and task-specific supervision, less overfitting repeated pair patterns.
 oldweights={"address":18,"social":20,"identity":14,"context":10,"facts":12,"human":10,"uncertainty":8,"math":4,"new_followup":4}
 available={k:v for k,v in oldweights.items() if k in trainrows and trainrows[k]}
 def choose(k,prefer_last):
  rr=[]
  for _ in range(a.batch):
   row,last=r.choice(trainrows[k]);rr.append(last if last and r.random()<prefer_last else row)
  return collate(rr)
 r=random.Random(909);opt=torch.optim.AdamW(m.parameters(),lr=1.2e-5);active=0;step=0;counts=collections.Counter();best=None;rank=None;curve=[];diagnostic_rank=None;diagnostic_step=None
 def meta():return dict(phase="dialog",steps=start_steps+step,tokens=sum(counts.values()),tokenizer_sha256=th,source_v8_dialog_sha=V8_HASH,source_v6_dialog_sha=V6_HASH,actual_optimizer_seconds=active)
 while step<a.max_steps and active<a.min_seconds:
  m.train();t=time.monotonic();opt.zero_grad(set_to_none=True)
  for g in opt.param_groups:g["lr"]=1.2e-5*(.4+.6*max(0.,1-active/max(1,a.min_seconds)))
  cycle=step%20
  if cycle in (0,5,10,15):
   x,y=pools[(r.choice(["old","fresh"]),"train")].batch(r,a.batch,128);l=loss(m,x,y);cat="language_replay"
  elif cycle in (1,9,17):
   x,y=pair_batch(tok,[r.choice(newpairs if cycle!=9 else pairs)]);l,gap=pair_loss(m,x,y);cat="counterfactual"
  elif cycle in (4,14):
   x,y,w=role_batch(rolerows,r,a.batch);l=role_loss(m,x,y,w);cat="role_language"
  elif cycle in (2,3,7,12,13,16,19):
   k=r.choices(["v9_task","v9_social","v9_context"],weights=[4,3,3],k=1)[0];x,y=choose(k,.65);l=answer_loss(m,x,y);cat=k
  else:
   k=r.choices(list(available),weights=list(available.values()),k=1)[0];x,y=choose(k,.55);l=anchor_loss(m,anchor,x,y);cat="anchored_"+k
  l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
  active+=time.monotonic()-t;step+=1;counts[cat]+=int((y!=PAD).sum())
  if step%100==0:print("V9 OPTIMIZER",step,"seconds",round(active,2),"loss",round(float(l.detach()),4),flush=True)
  if step%a.eval_every==0 or active>=a.min_seconds or step>=a.max_steps or a.smoke:
   now=dev();pd=now["pair_dev"]
   checks=dict(v9_gain=now["fresh_dev"]["passed"]>max(base6["fresh_dev"]["passed"],base8["fresh_dev"]["passed"]),
    preserve_v6=devset(base6["v6_dev"])<=devset(now["v6_dev"]),preserve_known=known_set(base6["known"])<=known_set(now["known"]),
    v8_dev_floor=now["v8_dev"]["passed"]>=base8["v8_dev"]["passed"],pair_floor=pd["correct_rankings"]>=base8["pair_dev"]["correct_rankings"],
    new20_floor=now["new20_dev"]["passed"]>=base6["new20_dev"]["passed"],dialog=now["dialog_nll"]<=base6["dialog_nll"]+.15,
    old_text=now["old_text_nll"]<=base6["old_text_nll"]+.20,fresh_text=now["fresh_text_nll"]<=base6["fresh_text_nll"]+.20)
   now.update(step=step,actual_optimizer_seconds=active,eligible=all(checks.values()),checks=checks);curve.append(now)
   atomic_json(out/"intermediate.json",curve);print("V9_DEV",json.dumps(now,ensure_ascii=False),flush=True)
   checkpoint(out/"last-dialog.pt",m,opt,meta())
   key=(now["fresh_dev"]["passed"],now["v6_dev"]["passed"],now["v8_dev"]["passed"],pd["correct_rankings"],-now["dialog_nll"])
   # Diagnostic selection uses development only, never final audit; no deployment implication.
   diag=(sum(checks.values()),*key)
   if diagnostic_rank is None or diag>diagnostic_rank:
    diagnostic_rank=diag;diagnostic_step=step;checkpoint(out/"diagnostic-dev.pt",m,opt,meta())
   if now["eligible"] and (rank is None or key>rank):
    rank=key;best=step;checkpoint(out/"candidate-dialog.pt",m,opt,meta())
   if a.smoke:break
 candidate=None;diagnostic=None;checks=None;decision="V6 retained: V9 has no eligible development checkpoint"
 if not a.smoke:
  def suite(rec):
   p=rec["prior"];v5=p["prior_safety"];v4=v5["prior_safety"];old=v4["old_safety"]
   return dict(v6=p["fresh_audit"]["passed"],v5=v5["fresh_audit"]["passed"],v4=v4["fresh_audit"]["passed"],frozen=old["frozen"]["passed"],original=old["original"]["passed"])
  if diagnostic_step:
   ck=load_previous(out/"diagnostic-dev.pt",th,"dialog");m.load_state_dict(ck["weights"]);del ck;diagnostic=audit()
  if best:
   ck=load_previous(out/"candidate-dialog.pt",th,"dialog");m.load_state_dict(ck["weights"]);candidate=audit()
   s6,sn=map(suite,[base6,candidate]);checks={k:sn[k]>=s6[k] for k in sn}
   checks.update(v9_gain=candidate["fresh_audit"]["passed"]>max(base6["fresh_audit"]["passed"],base8["fresh_audit"]["passed"]),
    v8_gain=candidate["v8_audit"]["passed"]>base8["v8_audit"]["passed"],
    pair_preserve=candidate["pair_audit"]["correct_rankings"]>=base8["pair_audit"]["correct_rankings"],
    new20_preserve=candidate["new20_audit"]["passed"]>=max(base6["new20_audit"]["passed"],base8["new20_audit"]["passed"]),
    preserve_v6_audit_examples=devset(base6["prior"]["fresh_audit"])<=devset(candidate["prior"]["fresh_audit"]),actual_20m=active>=1200)
   decision="V6 retained: V9 final audit rejected candidate"
   if all(checks.values()):
    torch.save({k:v for k,v in ck.items() if k!="optimizer"},out/"lumina10-dialog-weights.pt");decision="V9 accepted for review; no automatic deployment"
 report=dict(model="Own Lumina V9 task-followthrough and language replay",parameters=10105920,source_v8=V8_HASH,source_v6=V6_HASH,actual_optimizer_seconds=active,actual_optimizer_minutes=active/60,added_steps=step,token_counts=dict(counts),bins={k:len(v) for k,v in bins.items()},train_pairs=len(pairs),new_pairs=len(newpairs),removed_text_records=removed,selected_dev_step=best,diagnostic_dev_step=diagnostic_step,baseline_v6=base6,baseline_v8=base8,candidate=candidate,diagnostic=diagnostic,final_gate=checks,decision=decision,serving_file_sha=sha(out/"lumina10-dialog-weights.pt"),smoke=a.smoke)
 atomic_json(out/"report.json",report);print("V9_FINAL_REPORT",json.dumps(report,ensure_ascii=False),flush=True)
if __name__=="__main__":main()
