"""Lexia V14 Teacher ordinary. Own V8 weights, balanced bilingual consistency.

No private/root audit material or external models. True restricted native
compile/test and an independent two-language execution prediction diagnostic.
"""
import argparse,collections,random,json,math,time,shutil
from pathlib import Path
import torch
from torch.nn import functional as F
from .tokenizer import ByteBPE,PAD
from .train import model_hash,sha,encode_dialog,dialog_batch,score,generate
from .continue_training import atomic_json,collate
from .v8_train import pair_batch,pair_loss,anchor_loss,per_nll
from .expand20 import CONFIG20
from .lexia_pointer import PointerModel,POINTER_PARAMS
from .lexia_span_alignment import aligned_row,aligned_batch,aligned_loss
from .lexia_native import LANGS,native_eval
from .lexia_train import evaluate
from .lexia24h_train import PARENT_SHA,PARENT_WEIGHTS,TOKENIZER_SHA,fp32_model,optimizer,stronger,tree_hash,atomic_torch,verify_opt_fp32
from .lexia_v14_teacher_data import build_teacher

def consistency_loss(m,x,y,weight):
 logits=m(x);ce=per_nll(logits,y).mean()
 assert x.shape[0]==2
 ma=y[0]!=PAD;mb=y[1]!=PAD
 assert torch.equal(y[0,ma],y[1,mb])
 a=F.log_softmax(logits[0,ma],dim=-1);b=F.log_softmax(logits[1,mb],dim=-1)
 mix=torch.logaddexp(a,b)-math.log(2)
 js=.5*((a.exp()*(a-mix)).sum(-1)+(b.exp()*(b-mix)).sum(-1)).mean()
 return ce+weight*js,float(js.detach())
def pair_rows(tok,pairs):
 g=collections.defaultdict(list)
 for a,b in pairs:
  x=encode_dialog(tok,[(a["prompt"],a["answer"])]);y=encode_dialog(tok,[(b["prompt"],b["answer"])])
  if x and y:
   assert [z for z in x[1] if z!=PAD]==[z for z in y[1] if z!=PAD]
   g[a["lang"]].append((x,y))
 assert all(g[lg] for lg in LANGS);return g
def prep_pools(d,tok):
 out={"direct":pair_rows(tok,d["direct"]),"execution":pair_rows(tok,d["execution"])}
 old=collections.defaultdict(list);copy=collections.defaultdict(list);aligned=collections.defaultdict(list);contr=collections.defaultdict(list)
 for r in d["old"]:
  z=encode_dialog(tok,[(r["prompt"],r["answer"])])
  if z:old[r["lang"]].append(z)
 for r in d["copies"]:
  z=aligned_row(tok,r)
  if z:copy[r["lang"]].append(z)
 for a,b in d["direct"]:
  for r in (a,b):
   z=aligned_row(tok,r)
   if z:aligned[r["lang"]].append(z)
 for a,b in d["contrast"]:
  if encode_dialog(tok,[(a["prompt"],a["answer"])]) and encode_dialog(tok,[(b["prompt"],b["answer"])]):
   contr[a["lang"]].append(([(a["prompt"],a["answer"])],[(b["prompt"],b["answer"])]))
 out.update(old=old,copy=copy,aligned=aligned,contrast=contr)
 assert all(out[k][lg] for k in out for lg in LANGS) and old["python"]
 return out
@torch.no_grad()
def exec_pairs(m,tok,pairs):
 rows=[]
 for a,b in pairs:
  assert a["answer"]==b["answer"] and a["prompt_language"]=="ru" and b["prompt_language"]=="en" and a["source_code"]==b["source_code"] and a["input"]==b["input"]
  pair=[]
  for r in (a,b):
   g=generate(m,tok,r["prompt"],limit=24)
   correct=g["ended"] and g["valid_utf8"] and g["text"].strip().lower()==r["expected"]
   pair.append(dict(r,raw=g["text"],ended=g["ended"],correct=bool(correct)))
  rows.append(dict(language=a["lang"],name_style=a.get("name_style",""),expected=a["expected"],source_code=a["source_code"],input=a["input"],ru=pair[0],en=pair[1],both=all(r["correct"] for r in pair),same=pair[0]["raw"].strip().lower()==pair[1]["raw"].strip().lower()))
 flat=[x[l] for x in rows for l in ("ru","en")]
 return dict(total=len(flat),passed=sum(x["correct"] for x in flat),pairs_total=len(rows),both_correct=sum(x["both"] for x in rows),same_raw=sum(x["same"] for x in rows),by_prompt_language={l:dict(total=sum(x["prompt_language"]==l for x in flat),passed=sum(x["prompt_language"]==l and x["correct"] for x in flat),true_total=sum(x["prompt_language"]==l and x["expected"]=="true" for x in flat),false_total=sum(x["prompt_language"]==l and x["expected"]=="false" for x in flat),true_correct=sum(x["prompt_language"]==l and x["expected"]=="true" and x["correct"] for x in flat),false_correct=sum(x["prompt_language"]==l and x["expected"]=="false" and x["correct"] for x in flat)) for l in ("ru","en")},rows=rows,scope="identical code/input/expected, both Russian and English; no runtime solver")
def direct_pairs(strong,source):
 rs=strong["rows"];assert len(rs)==len(source) and len(rs)%2==0
 pairs=[]
 for i in range(0,len(rs),2):
  a,b=source[i:i+2];u,v=rs[i:i+2]
  assert a["prompt_language"]=="ru" and b["prompt_language"]=="en" and a["answer"]==b["answer"] and a["tests"]==b["tests"]
  pairs.append(dict(language=a["lang"],kind=a["kind"],expected_code=a["answer"],ru=u,en=v,both=bool(u["passed"] and v["passed"])))
 return dict(total=len(pairs),both_correct=sum(x["both"] for x in pairs),novel_total=sum(x["kind"]=="unseen_family" for x in pairs),novel_both_correct=sum(x["kind"]=="unseen_family" and x["both"] for x in pairs),rows=pairs)
def build_eval(d,tok,smoke):
 rr=random.Random(14141);devold=[]
 for lg in ("csharp","cpp","python"):
  subset=[r for r in d["devold"] if r["lang"]==lg];devold.extend(rr.sample(subset,min(7,len(subset))))
 seen={r["prompt"] for r in devold};devold.extend(r for r in d["devold"][-12:] if r["prompt"] not in seen)
 dev=d["dev"];audit=d["audit"];oldaudit=d["auditold"]
 if smoke:
  devold=[r for r in devold if r["lang"] in LANGS][:2];oldaudit=[r for r in oldaudit if r["lang"] in LANGS][:2]
  # first two complete bilingual pairs, one per native language
  dev=dev[:4];audit=audit[:4]
 rows=[encode_dialog(tok,[(r["prompt"],r["answer"])]) for r in devold+dev]
 batches=[dialog_batch(rows,random.Random(1414+i),4) for i in range(12)]
 def metric(m,final=False):
  a,b=(oldaudit,audit) if final else (devold,dev)
  old=evaluate(m,tok,a,allow_missing=False);fresh=evaluate(m,tok,b,allow_missing=False)
  s=stronger(fresh["rows"],b,smoke=False);dp=direct_pairs(s,b)
  e=d["exaudit"] if final else d["execdev"]
  if smoke:e=e[:2]
  ex=exec_pairs(m,tok,e)
  return dict(frozen=old,fresh=fresh,strong_fresh=s,direct_bilingual=dp,execution_bilingual=ex,nll=score(m,batches),weights_hash=model_hash(m))
 return metric
def native_pass(r):return sum(r["by_language"][l]["passed"] for l in LANGS)
def rank(e,b):
 return (native_pass(e["frozen"])>=native_pass(b["frozen"]),e["strong_fresh"]["by_kind"]["unseen_family"]["passed"],e["direct_bilingual"]["novel_both_correct"],e["strong_fresh"]["passed"],native_pass(e["frozen"]),e["execution_bilingual"]["both_correct"],-e["nll"])
def gates(e,b):
 return dict(old_native_no_regression=native_pass(e["frozen"])>=native_pass(b["frozen"]),old_python_no_regression=e["frozen"]["by_language"]["python"]["passed"]>=b["frozen"]["by_language"]["python"]["passed"],new_novel_strong_gain=e["strong_fresh"]["by_kind"]["unseen_family"]["passed"]>b["strong_fresh"]["by_kind"]["unseen_family"]["passed"],new_bilingual_novel_gain=e["direct_bilingual"]["novel_both_correct"]>b["direct_bilingual"]["novel_both_correct"],new_strong_gain=e["strong_fresh"]["passed"]>b["strong_fresh"]["passed"],execution_both_no_regression=e["execution_bilingual"]["both_correct"]>=b["execution_bilingual"]["both_correct"],known_v8_preserved=all(next((q["passed"] for q in e["frozen"]["rows"] if q["prompt"]==r["prompt"]),False) for r in b["frozen"]["rows"] if r["passed"] and any(n in r["prompt"] for n in ("flux_7","origin","zun_7","mer_9","rav_9","mon_9"))),native_execution_available=e["frozen"]["execution_unavailable"]==e["strong_fresh"]["execution_unavailable"]==0)
def preflight(d,smoke):
 rng=random.Random(1414)
 for lg in LANGS:
  rs=[r for r in d["refs"] if r["lang"]==lg];rows=rng.sample(rs,4 if smoke else 32)
  checks=native_eval([(r["answer"],r) for r in rows],lg,allow_missing=False)
  assert all(q["compiled"] and q["passed"] and q["execution_available"] for q in checks)
  print("LEXIA14_TEACHER_TRAIN_REFERENCE",lg,len(checks),sum(q["passed"] for q in checks),flush=True)
  held=[dict(r,tests=r["strong"]["tests"]) for r in d["dev"]+d["audit"] if r["lang"]==lg and r["prompt_language"]=="ru"]
  if smoke:held=held[:2]
  checks=native_eval([(r["answer"],r) for r in held],lg,allow_missing=False)
  assert all(q["compiled"] and q["passed"] and q["execution_available"] for q in checks)
  print("LEXIA14_TEACHER_HELD_REFERENCE",lg,len(checks),sum(q["passed"] for q in checks),flush=True)
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--previous",required=True);ap.add_argument("--out",required=True);ap.add_argument("--min-seconds",type=float,default=1200);ap.add_argument("--max-steps",type=int,default=10000);ap.add_argument("--eval-every",type=int,default=900);ap.add_argument("--threads",type=int,default=4);ap.add_argument("--smoke",action="store_true");a=ap.parse_args()
 if not a.smoke:assert 1200<=a.min_seconds<=1800 and 300<=a.eval_every<=1000 and a.max_steps<=12000
 else:assert a.max_steps==3
 assert 1<=a.threads<=4
 torch.manual_seed(141440);torch.set_num_threads(a.threads);torch.use_deterministic_algorithms(True)
 prev=Path(a.previous);out=Path(a.out);out.mkdir(parents=True,exist_ok=True);assert not any(out.iterdir())
 source=prev/"lexia20-v8-candidate.pt";assert sha(source)==PARENT_SHA and sha(prev/"tokenizer.json")==TOKENIZER_SHA
 ck=torch.load(source,map_location="cpu",weights_only=True);assert ck["format"]=="lexia20m-pointer-v1" and ck["config"]==CONFIG20 and ck["steps"]==13255
 m=fp32_model(ck["weights"]);anchor=fp32_model(ck["weights"]);del ck
 assert model_hash(m)==model_hash(anchor)==PARENT_WEIGHTS;anchor.eval();anchor.requires_grad_(False)
 tok=ByteBPE.load(prev/"tokenizer.json");shutil.copy2(prev/"tokenizer.json",out/"tokenizer.json")
 d=build_teacher();atomic_json(out/"curriculum-stats.json",d["stats"])
 for k in ("dev","audit","execdev","exaudit"):atomic_json(out/(k+".json"),d[k])
 preflight(d,a.smoke);p=prep_pools(d,tok)
 encoded={k:{l:len(v) for l,v in g.items()} for k,g in p.items()};atomic_json(out/"encoded-pools.json",encoded)
 metric=build_eval(d,tok,a.smoke);base_dev=metric(anchor);base_audit=metric(anchor,True)
 atomic_json(out/"baseline-dev.json",base_dev);atomic_json(out/"baseline-audit.json",base_audit)
 opt=optimizer(m);rng=random.Random(1414);steps=0;active=0.;curve=[];counts=collections.Counter();best_step=0;best_key=rank(base_dev,base_dev);js_sum=0.;js_count=0
 def save_best(step):
  atomic_torch(dict(format="lexia20m-pointer-v1",weights=m.state_dict(),config=CONFIG20,pointer_dim=64,parameters=POINTER_PARAMS,steps=13255+step,phase="coding",model="Synthesis Lexia V14 Teacher ordinary",tokenizer_sha256=TOKENIZER_SHA,source_checkpoint_sha=PARENT_SHA),out/"best.pt")
 save_best(0)
 while steps<a.max_steps and (a.smoke or active<a.min_seconds):
  m.train();st=time.monotonic();opt.zero_grad(set_to_none=True);decay=.4+.6*max(0.,1-active/max(1,a.min_seconds))
  opt.param_groups[0]["lr"]=2.5e-5*decay;opt.param_groups[1]["lr"]=2e-5*decay
  kind=("direct","execution","old","aligned","execution","old","direct","contrast","copy","old")[steps%10]
  lg=rng.choice(list(LANGS)) if kind!="old" else rng.choices(["csharp","cpp","python"],weights=[43,42,15],k=1)[0]
  if kind in ("direct","execution"):
   x,y=collate(list(rng.choice(p[kind][lg])));loss,js=consistency_loss(m,x,y,.20 if kind=="direct" else .45);js_sum+=js;js_count+=1
  elif kind in ("aligned","copy"):
   x,y,w,al=aligned_batch(p[kind][lg],rng,n=3);loss,_=aligned_loss(m,x,y,w,al)
  elif kind=="contrast":
   x,y=pair_batch(tok,[rng.choice(p[kind][lg])]);loss,_=pair_loss(m,x,y)
  else:
   x,y=collate([rng.choice(p[kind][lg]) for _ in range(4)]);loss=anchor_loss(m,anchor,x,y)
  assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step();verify_opt_fp32(opt)
  steps+=1;active+=time.monotonic()-st;counts[lg+"_"+kind]+=int((y!=PAD).sum())
  if steps%100==0:print("LEXIA14_TEACHER_STEP",steps,"optimizer_seconds",round(active,3),"loss",round(float(loss.detach()),5),flush=True)
  if steps%a.eval_every==0 or steps>=a.max_steps or (not a.smoke and active>=a.min_seconds):
   ev=metric(m);k=rank(ev,base_dev);ev.update(step=steps,optimizer_seconds=active,rank=list(k));curve.append(ev);atomic_json(out/"dev-curve.json",curve)
   if k>best_key:best_key=k;best_step=steps;save_best(steps)
   print("LEXIA14_TEACHER_DEV",json.dumps(dict(step=steps,rank=k,best_step=best_step)),flush=True)
 # Real trained final state, FP32 AdamW and exact save/load verification.
 latest=out/"last-exact.pt"
 before=dict(weights=model_hash(m),optimizer=tree_hash(opt.state_dict()),rng=tree_hash(rng.getstate()))
 atomic_torch(dict(format="lexia14-teacher-exact-v1",weights=m.state_dict(),optimizer=opt.state_dict(),rng=rng.getstate(),torch_rng=torch.get_rng_state(),config=CONFIG20,steps=13255+steps,tokenizer_sha=TOKENIZER_SHA,optimizer_seconds=active),latest)
 saved=torch.load(latest,map_location="cpu",weights_only=True);reloaded=fp32_model(saved["weights"]);o=optimizer(reloaded);o.load_state_dict(saved["optimizer"]);verify_opt_fp32(o)
 after=dict(weights=model_hash(reloaded),optimizer=tree_hash(o.state_dict()),rng=tree_hash(saved["rng"]));assert before==after and before["weights"]!=PARENT_WEIGHTS
 verify=dict(exact_save_load=True,actual_backward_updates=steps,before=before,after=after,checkpoint_sha=sha(latest),bytes=latest.stat().st_size)
 atomic_json(out/"save-load-verification.json",verify)
 selected=fp32_model(torch.load(out/"best.pt",map_location="cpu",weights_only=True)["weights"])
 held=base_audit if best_step==0 else metric(selected,True)
 g=gates(held,base_audit);g["actual_20m"]=active>=1200
 report=dict(model="Synthesis Lexia V14 Teacher ordinary",parameters=POINTER_PARAMS,source_sha=PARENT_SHA,source_weights=PARENT_WEIGHTS,tokenizer_sha=TOKENIZER_SHA,optimizer_seconds=active,optimizer_minutes=active/60,updates=steps,selected_dev_step=best_step,selected_weights_hash=model_hash(selected),last_weights_hash=before["weights"],curriculum=d["stats"],encoded_pools=encoded,train_tokens=dict(counts),consistency_batches=js_count,mean_js=js_sum/max(1,js_count),save_load_verification=verify,baseline=base_audit,heldout=held,gates=g,decision="candidate improved for private independent review only" if all(g.values()) else "V8 retained; candidate not promoted",smoke=a.smoke,no_deployment=True,private_audit_used=False)
 atomic_json(out/"report.json",report);print("LEXIA14_TEACHER_FINAL_REPORT",json.dumps(report,ensure_ascii=False),flush=True)
if __name__=="__main__":main()
