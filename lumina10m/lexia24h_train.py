"""Lexia 24h Experimental: bounded, exactly resumable own FP32 training.

Only original V8 weights and own generated scalar code data. Restricted native
test harness; no external model, no inference repair or execution solver.
"""
import argparse,collections,hashlib,json,math,os,random,shutil,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .tokenizer import ByteBPE,PAD
from .train import model_hash,sha,encode_dialog,dialog_batch,score,generate
from .continue_training import atomic_json,collate
from .v8_train import pair_batch,pair_loss,anchor_loss,per_nll
from .expand20 import CONFIG20
from .lexia_pointer import PointerModel,POINTER_PARAMS
from .lexia_span_alignment import aligned_row,aligned_batch,aligned_loss
from .lexia_native import LANGS,native_eval,parse_expression,interpret,validate
from .lexia_train import evaluate
from .lexia_sandbox import evaluate_code
from .lexia_v13_data import probes
from .lexia24h_data import build_long,data_hash
PARENT_SHA="aad5b5e47c3303a2df466b74eb43eddd501c859c58af4fbd403f3cb0a3e7242c"
PARENT_WEIGHTS="1332910610ab1589c49eb6e3fe463b2a3f2d538e5b41eea603b6d7fd56793147"
TOKENIZER_SHA="42534fbbef1620b2c1ebc1e31608463c6315d3be192ab0bbb0ff65638481517a"
FORMAT="lexia24h-fp32-exact-v1"
SEED=242401
SEMANTIC_FIRST_STEPS=12000
def seed_all():
 random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
def pack_rng(rng):
 ns=np.random.get_state()
 return dict(python=random.getstate(),numpy=(ns[0],ns[1].tolist(),int(ns[2]),int(ns[3]),float(ns[4])),torch=torch.get_rng_state(),batch=rng.getstate())
def unpack_rng(r,rng):
 random.setstate(r["python"]);n=r["numpy"];np.random.set_state((n[0],np.array(n[1],dtype=np.uint32),n[2],n[3],n[4]));torch.set_rng_state(r["torch"]);rng.setstate(r["batch"])
def tree_hash(obj):
 h=hashlib.sha256()
 def walk(x):
  if isinstance(x,torch.Tensor):
   h.update(b"T");h.update(str(x.dtype).encode());h.update(str(tuple(x.shape)).encode());h.update(x.detach().cpu().contiguous().numpy().tobytes())
  elif isinstance(x,dict):
   h.update(b"D")
   for k in sorted(x,key=str):walk(k);walk(x[k])
  elif isinstance(x,(tuple,list)):
   h.update(b"L")
   for a in x:walk(a)
  else:h.update(repr(x).encode());h.update(b";")
 walk(obj);return h.hexdigest()
def atomic_torch(obj,path):
 path=Path(path);tmp=path.with_suffix(".tmp.pt");torch.save(obj,tmp);os.replace(tmp,path)
def fp32_model(state):
 m=PointerModel();m.load_state_dict(state,strict=True)
 assert sum(p.numel() for p in m.parameters())==POINTER_PARAMS==20010881
 assert all(p.dtype==torch.float32 for p in m.parameters())
 return m
def optimizer(m):
 base=[];pointer=[]
 for n,p in m.named_parameters():(pointer if n.startswith("copy_") else base).append(p)
 return torch.optim.AdamW([{"params":pointer,"lr":3e-5},{"params":base,"lr":3e-5}],foreach=False)
def verify_opt_fp32(opt):
 for state in opt.state.values():
  for k,v in state.items():
   if isinstance(v,torch.Tensor) and k in ("exp_avg","exp_avg_sq"):assert v.dtype==torch.float32
def pools(d,tok):
 out={}
 for k in ("old","execution","inverse"):
  g=collections.defaultdict(list)
  for r in d[k]:
   z=encode_dialog(tok,[(r["prompt"],r["answer"])])
   if z:g[r["lang"]].append(z)
  out[k]=g
 for k,source in (("direct",d["grammar"]+d["paraphrases"]),("copies",d["copies"])):
  g=collections.defaultdict(list)
  for r in source:
   z=aligned_row(tok,r)
   if z:g[r["lang"]].append(z)
  out[k]=g
 g=collections.defaultdict(list)
 for a,b in d["execution_pairs"]:
  if encode_dialog(tok,[(a["prompt"],a["answer"])]) and encode_dialog(tok,[(b["prompt"],b["answer"])]):
   g[a["lang"]].append(([(a["prompt"],a["answer"])],[(b["prompt"],b["answer"])]))
 out["pairs"]=g
 assert all(out[k][lg] for k in out for lg in LANGS) and out["old"]["python"]
 return out
def one_step(m,anchor,opt,tok,p,rng,step):
 # Deterministic schedule by optimizer step, not time. Exact resume invariant.
 slot=step%10
 pre=step<SEMANTIC_FIRST_STEPS
 if pre:kind=("execution","pairs","execution","inverse","direct","execution","pairs","old","execution","old")[slot]
 else:kind=("direct","execution","direct","old","copies","direct","pairs","old","inverse","direct")[slot]
 lg=rng.choice(list(LANGS)) if kind!="old" else rng.choices(["csharp","cpp","python"],weights=[43,42,15],k=1)[0]
 decay=.35+.65*math.sqrt(1/(1+step/30000))
 opt.param_groups[0]["lr"]=2.5e-5*decay
 opt.param_groups[1]["lr"]=(3e-5 if pre else 2.5e-5)*decay
 m.train();opt.zero_grad(set_to_none=True)
 if kind in ("direct","copies"):
  x,y,w,a=aligned_batch(p[kind][lg],rng,n=3 if kind=="direct" else 4);obj,_=aligned_loss(m,x,y,w,a)
 elif kind=="pairs":
  x,y=pair_batch(tok,[rng.choice(p["pairs"][lg])]);obj,_=pair_loss(m,x,y)
 else:
  x,y=collate([rng.choice(p[kind][lg]) for _ in range(4)])
  obj=anchor_loss(m,anchor,x,y) if kind=="old" else per_nll(m(x),y).mean()
 if not torch.isfinite(obj):raise RuntimeError("nonfinite optimizer objective")
 obj.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
 verify_opt_fp32(opt)
 return float(obj.detach()),lg+"_"+kind,int((y!=PAD).sum())
def stronger(observed,source,smoke=False):
 out=[]
 for row,r in zip(observed,source):
  assert row["prompt"]==r["prompt"]
  out.append(dict(language=r["lang"],kind=r["kind"],name_style=r.get("name_style","constant"),prompt=r["prompt"],raw=row["raw"],generation=row["generation"],expected_code=r["answer"],fixed_tests=r["strong"]["tests"],counterexample=None))
 for lg in LANGS:
  ix=[i for i,r in enumerate(source) if r["lang"]==lg]
  if not ix:continue
  checks=native_eval([(out[i]["raw"],dict(source[i],tests=source[i]["strong"]["tests"])) for i in ix],lg,allow_missing=smoke)
  for i,v in zip(ix,checks):
   o=out[i];r=source[i];o.update(v)
   o["fixed_passed"]=bool(v["passed"] and o["generation"]["valid_utf8"] and o["generation"]["ended"]);o["passed"]=o["fixed_passed"]
   if not o["fixed_passed"]:continue
   expected=parse_expression(validate(r["answer"],r),r["args"],r["ret"])
   actual=parse_expression(validate(o["raw"],r),r["args"],r["ret"])
   visited={tuple(t["args"]) for t in r["strong"]["tests"]};searched=0
   for args1 in probes(expected,r["args"],seed=2427):
    if tuple(args1) in visited:continue
    env=dict(zip(r["args"],args1))
    try:want=interpret(expected,env)
    except ValueError:continue
    searched+=1
    try:got=interpret(actual,env)
    except ValueError:got="invalid_bounded_expression"
    if got==want:continue
    test=dict(r,tests=[dict(args=args1,expected=want)])
    verified=native_eval([(r["answer"],test),(o["raw"],test)],lg,allow_missing=smoke)
    assert verified[0]["passed"] and not verified[1]["passed"]
    o["counterexample"]=dict(args=args1,expected=want,model_actual=got,native_reference=verified[0],native_candidate=verified[1]);o["passed"]=False;break
   o["search_cases"]=searched
 def cnt(rows):return dict(total=len(rows),fixed_passed=sum(r["fixed_passed"] for r in rows),passed=sum(r["passed"] for r in rows),compiled=sum(r["compiled"] for r in rows),tests_passed=sum(r["tests_passed"] for r in rows),tests_total=sum(r["tests_total"] for r in rows),counterexamples=sum(r["counterexample"] is not None for r in rows),execution_unavailable=sum(r["execution_available"] is False for r in rows))
 return dict(**cnt(out),by_kind={k:cnt([r for r in out if r["kind"]==k]) for k in ("unseen_family","unseen_constant")},rows=out,scope="fixed adversarial tests then bounded candidate-specific search; not formal equivalence")
@torch.no_grad()
def exec_diagnostic(m,tok,rows):
 out=[]
 for r in rows:
  g=generate(m,tok,r["prompt"],limit=24)
  good=g["ended"] and g["valid_utf8"] and g["text"].strip().lower()==r["expected"]
  out.append(dict(r,raw=g["text"],ended=g["ended"],correct=bool(good)))
 return dict(total=len(out),passed=sum(r["correct"] for r in out),by_language={lg:sum(r["correct"] for r in out if r["lang"]==lg) for lg in LANGS},rows=out,scope="model predicts exact output; no runtime solver used")
def build_eval(d,tok,smoke):
 rr=random.Random(2910);devold=[]
 for lg in ("csharp","cpp","python"):
  subset=[r for r in d["devold"] if r["lang"]==lg]
  devold.extend(rr.sample(subset,min(8,len(subset))))
 seen={r["prompt"] for r in devold}
 devold.extend(r for r in d["devold"][-20:] if r["prompt"] not in seen)
 dev=d["dev"];audit=d["audit"];oldaudit=d["auditold"]
 if smoke:
  devold=[r for r in devold if r["lang"]=="cpp"][:1]
  oldaudit=[r for r in oldaudit if r["lang"]=="cpp"][:1]
  dev=[r for r in dev if r["lang"]=="cpp"][:1]
  audit=[r for r in audit if r["lang"]=="cpp"][:1]
 devrows=[encode_dialog(tok,[(r["prompt"],r["answer"])]) for r in devold+dev]
 ev_batches=[dialog_batch(devrows,random.Random(2424+i),4) for i in range(12)]
 def metric(m,final=False):
  a,b=(oldaudit,audit) if final else (devold,dev)
  frozen=evaluate(m,tok,a,allow_missing=smoke);fresh=evaluate(m,tok,b,allow_missing=smoke)
  stronger_result=stronger(fresh["rows"],b,smoke)
  e=d["execution_audit"] if final else d["execution_dev"][::2]
  if smoke:e=[r for r in e if r["lang"]=="cpp"][:2]
  ex=exec_diagnostic(m,tok,e)
  return dict(frozen=frozen,fresh=fresh,strong_fresh=stronger_result,execution_diagnostic=ex,nll=score(m,ev_batches),weights_hash=model_hash(m))
 return metric
def native_pass(r):return sum(r["by_language"][lg]["passed"] for lg in LANGS)
def rank(ev,base):
 return (native_pass(ev["frozen"])>=native_pass(base["frozen"]),ev["strong_fresh"]["by_kind"]["unseen_family"]["passed"],ev["strong_fresh"]["passed"],native_pass(ev["frozen"]),ev["execution_diagnostic"]["passed"],-ev["nll"])
def gates(ev,base):
 return dict(old_native_no_regression=native_pass(ev["frozen"])>=native_pass(base["frozen"]),old_python_no_regression=ev["frozen"]["by_language"]["python"]["passed"]>=base["frozen"]["by_language"]["python"]["passed"],fresh_strong_gain=ev["strong_fresh"]["passed"]>base["strong_fresh"]["passed"],novel_strong_gain=ev["strong_fresh"]["by_kind"]["unseen_family"]["passed"]>base["strong_fresh"]["by_kind"]["unseen_family"]["passed"],previous_v8_known_preserved=all(next((q["passed"] for q in ev["frozen"]["rows"] if q["prompt"]==r["prompt"]),False) for r in base["frozen"]["rows"] if r["passed"] and any(n in r["prompt"] for n in ("flux_7","origin","zun_7","mer_9","rav_9"))),native_execution_available=ev["frozen"]["execution_unavailable"]==ev["strong_fresh"]["execution_unavailable"]==0)
def best_save(folder,m,step,metric):
 atomic_torch(dict(format="lexia20m-pointer-v1",weights=m.state_dict(),config=CONFIG20,parameters=POINTER_PARAMS,pointer_dim=64,steps=13255+step,phase="coding",model="Lexia 24h Experimental",tokenizer_sha256=TOKENIZER_SHA,source_checkpoint_sha=PARENT_SHA,selection="dev only",dev_weights_hash=metric["weights_hash"]),Path(folder)/"best.pt")
def save_state(folder,m,opt,rng,meta):
 folder=Path(folder);verify_opt_fp32(opt)
 ck=dict(format=FORMAT,weights=m.state_dict(),optimizer=opt.state_dict(),rng=pack_rng(rng),config=CONFIG20,parameters=POINTER_PARAMS,meta=meta)
 atomic_torch(ck,folder/"state.pt")
 manifest=dict(format=FORMAT,state_sha=sha(folder/"state.pt"),state_bytes=(folder/"state.pt").stat().st_size,anchor_sha=sha(folder/"anchor.pt"),best_sha=sha(folder/"best.pt"),tokenizer_sha=sha(folder/"tokenizer.json"),base_dev_sha=sha(folder/"baseline-dev.json"),base_audit_sha=sha(folder/"baseline-audit.json"),model_hash=model_hash(m),optimizer_hash=tree_hash(opt.state_dict()),**meta)
 atomic_json(folder/"state.json",manifest)
 return manifest
def load_state(folder,prev_stage,deadline,dh,threads):
 folder=Path(folder);man=json.loads((folder/"state.json").read_text());assert man["format"]==FORMAT
 for name,key in (("state.pt","state_sha"),("anchor.pt","anchor_sha"),("best.pt","best_sha"),("tokenizer.json","tokenizer_sha"),("baseline-dev.json","base_dev_sha"),("baseline-audit.json","base_audit_sha")):assert sha(folder/name)==man[key],name
 assert man["state_bytes"]==(folder/"state.pt").stat().st_size
 ck=torch.load(folder/"state.pt",map_location="cpu",weights_only=True)
 meta=ck["meta"];assert ck["format"]==FORMAT and ck["config"]==CONFIG20 and ck["parameters"]==POINTER_PARAMS
 assert meta["stage"]==prev_stage and meta["deadline"]==deadline and meta["data_hash"]==dh and meta["threads"]==threads and meta["parent_sha"]==PARENT_SHA and meta["step"]==man["step"]
 m=fp32_model(ck["weights"]);opt=optimizer(m);opt.load_state_dict(ck["optimizer"]);verify_opt_fp32(opt)
 assert model_hash(m)==man["model_hash"] and tree_hash(opt.state_dict())==man["optimizer_hash"]
 anchor=fp32_model(torch.load(folder/"anchor.pt",map_location="cpu",weights_only=True));assert model_hash(anchor)==PARENT_WEIGHTS;anchor.eval();anchor.requires_grad_(False)
 rng=random.Random();unpack_rng(ck["rng"],rng)
 return m,anchor,opt,rng,meta,man
def new_state(source,folder):
 source=Path(source);folder=Path(folder)
 assert sha(source/"lexia20-v8-candidate.pt")==PARENT_SHA and sha(source/"tokenizer.json")==TOKENIZER_SHA
 ck=torch.load(source/"lexia20-v8-candidate.pt",map_location="cpu",weights_only=True)
 assert ck["format"]=="lexia20m-pointer-v1" and ck["config"]==CONFIG20 and ck["steps"]==13255
 m=fp32_model(ck["weights"]);assert model_hash(m)==PARENT_WEIGHTS
 anchor=fp32_model(ck["weights"]);anchor.eval();anchor.requires_grad_(False)
 atomic_torch(anchor.state_dict(),folder/"anchor.pt");shutil.copy2(source/"tokenizer.json",folder/"tokenizer.json")
 return m,anchor,optimizer(m),random.Random(SEED+7)
def native_preflight(d,smoke):
 refs=d["native_preflight"]
 for lg in LANGS:
  selected=[r for r in refs if r["lang"]==lg]
  if smoke:selected=selected[:4] if lg=="cpp" else []
  if not selected:continue
  rs=native_eval([(r["answer"],r) for r in selected],lg,allow_missing=smoke)
  assert all(x["compiled"] and x["passed"] and x["execution_available"] for x in rs)
  print("LEXIA24H_TRAIN_REFERENCE",lg,len(rs),sum(x["passed"] for x in rs),flush=True)
 for lg in LANGS:
  rs=[dict(r,tests=r["strong"]["tests"]) for r in d["dev"]+d["audit"] if r["lang"]==lg]
  if smoke:rs=rs[:2] if lg=="cpp" else []
  if not rs:continue
  q=native_eval([(r["answer"],r) for r in rs],lg,allow_missing=smoke)
  assert all(x["compiled"] and x["passed"] for x in q)
  print("LEXIA24H_STRONG_REFERENCE",lg,len(q),sum(x["passed"] for x in q),flush=True)
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--parent");ap.add_argument("--state",required=True);ap.add_argument("--out",required=True);ap.add_argument("--stage",type=int,required=True);ap.add_argument("--deadline",type=int,required=True);ap.add_argument("--train-until",type=int,required=True);ap.add_argument("--threads",type=int,default=4);ap.add_argument("--smoke",action="store_true")
 a=ap.parse_args()
 assert 1<=a.stage<=6 and 1<=a.threads<=4 and a.train_until<a.deadline
 if not a.smoke:assert a.deadline-time.time()<=86400+120 and a.train_until-time.time()<=4.5*3600+120
 seed_all();torch.set_num_threads(a.threads);torch.use_deterministic_algorithms(True)
 if a.smoke:assert a.stage==1
 folder=Path(a.state);out=Path(a.out);folder.mkdir(parents=True,exist_ok=True);out.mkdir(parents=True,exist_ok=True)
 assert not any(out.iterdir())
 d=build_long();dh=data_hash(d);atomic_json(out/"data-manifest.json",dict(data_hash=dh,stats=d["stats"],original_historical_tests_preserved=True))
 for k in ("dev","audit","execution_audit"):atomic_json(out/(k+".json"),d[k])
 if a.stage==1:
  assert a.parent and not (folder/"state.pt").exists()
  m,anchor,opt,rng=new_state(a.parent,folder);meta=dict(stage=1,deadline=a.deadline,data_hash=dh,threads=a.threads,parent_sha=PARENT_SHA,step=0,optimizer_seconds=0.,counts={},loss_sum=0.,best_step=0,best_key=None,best_weights_hash=PARENT_WEIGHTS)
 else:
  assert not a.parent
  m,anchor,opt,rng,meta,prev=load_state(folder,a.stage-1,a.deadline,dh,a.threads)
  print("LEXIA24H_RESUME",json.dumps(dict(previous_stage=a.stage-1,step=meta["step"],state_sha=prev["state_sha"],model_hash=prev["model_hash"],optimizer_hash=prev["optimizer_hash"])),flush=True)
  meta["stage"]=a.stage
 tok=ByteBPE.load(folder/"tokenizer.json");assert sha(folder/"tokenizer.json")==TOKENIZER_SHA
 native_preflight(d,a.smoke)
 p=pools(d,tok);stats={k:{lg:len(v) for lg,v in g.items()} for k,g in p.items()};atomic_json(out/"encoded-pools.json",stats)
 metric=build_eval(d,tok,a.smoke)
 if a.stage==1:
  base_dev=metric(anchor);base_audit=metric(anchor,True)
  atomic_json(folder/"baseline-dev.json",base_dev);atomic_json(folder/"baseline-audit.json",base_audit)
  meta["best_key"]=list(rank(base_dev,base_dev));best_save(folder,m,0,base_dev)
 else:
  base_dev=json.loads((folder/"baseline-dev.json").read_text());base_audit=json.loads((folder/"baseline-audit.json").read_text())
 start_step=meta["step"];start_seconds=meta["optimizer_seconds"];curve=[]
 if a.smoke:
  # Compare same exact next train step with and without save/reload from REAL V8.
  loss,cat,n=one_step(m,anchor,opt,tok,p,rng,0);meta["step"]=1;meta["counts"][cat]=n;meta["loss_sum"]=loss
  man=save_state(folder,m,opt,rng,meta)
  l1,c1,n1=one_step(m,anchor,opt,tok,p,rng,1)
  expected=dict(weights=model_hash(m),optimizer=tree_hash(opt.state_dict()),rng=tree_hash(pack_rng(rng)),loss=l1,category=c1,tokens=n1)
  m,anchor,opt,rng,meta,loaded=load_state(folder,1,a.deadline,dh,a.threads)
  l2,c2,n2=one_step(m,anchor,opt,tok,p,rng,1)
  actual=dict(weights=model_hash(m),optimizer=tree_hash(opt.state_dict()),rng=tree_hash(pack_rng(rng)),loss=l2,category=c2,tokens=n2)
  assert expected==actual and man["state_sha"]==loaded["state_sha"]
  meta["step"]=2;meta["counts"][c2]=meta["counts"].get(c2,0)+n2;meta["loss_sum"]+=l2
  l3,c3,n3=one_step(m,anchor,opt,tok,p,rng,2);meta["step"]=3
  atomic_json(out/"exact-resume-smoke.json",dict(exact_match=True,uninterrupted=expected,resumed=actual,state_sha=man["state_sha"],data_hash=dh,real_parent=PARENT_WEIGHTS))
  ev=metric(m,True);atomic_json(out/"smoke-evaluation.json",ev)
  print("LEXIA24H_EXACT_SMOKE",json.dumps(dict(exact_match=True,steps=3,uninterrupted=expected,resumed=actual,counts=stats,data=d["stats"]),ensure_ascii=False),flush=True)
  return
 # Save early and periodically so failure artifacts can retain exact latest state.
 manifest=save_state(folder,m,opt,rng,meta);last_save=time.monotonic();last_eval=meta["step"]
 while time.time()<a.train_until:
  st=time.monotonic();loss,cat,n=one_step(m,anchor,opt,tok,p,rng,meta["step"]);elapsed=time.monotonic()-st
  meta["step"]+=1;meta["optimizer_seconds"]+=elapsed;meta["loss_sum"]+=loss;meta["counts"][cat]=meta["counts"].get(cat,0)+n
  if meta["step"]%250==0:print("LEXIA24H_STEP",meta["step"],"active_seconds",round(meta["optimizer_seconds"],3),"loss",round(loss,5),"category",cat,flush=True)
  if meta["step"]-last_eval>=2000 and time.time()<a.train_until-900:
   ev=metric(m);key=rank(ev,base_dev);ev.update(step=meta["step"],optimizer_seconds=meta["optimizer_seconds"],rank=list(key));curve.append(ev);atomic_json(out/"dev-curve.json",curve);last_eval=meta["step"]
   if key>tuple(meta["best_key"]):
    best_save(folder,m,meta["step"],ev);meta["best_step"]=meta["step"];meta["best_key"]=list(key);meta["best_weights_hash"]=ev["weights_hash"]
   print("LEXIA24H_DEV",json.dumps(dict(step=meta["step"],rank=key,best_step=meta["best_step"],strong=ev["strong_fresh"]["passed"],execution=ev["execution_diagnostic"]["passed"]),ensure_ascii=False),flush=True)
  if time.monotonic()-last_save>=1800:
   manifest=save_state(folder,m,opt,rng,meta);last_save=time.monotonic()
 # Final dev selection only if safe time remains, then save full exact state before audit.
 if time.time()<a.deadline-1000:
  ev=metric(m);key=rank(ev,base_dev);ev.update(step=meta["step"],optimizer_seconds=meta["optimizer_seconds"],rank=list(key));curve.append(ev);atomic_json(out/"dev-curve.json",curve)
  if key>tuple(meta["best_key"]):
   best_save(folder,m,meta["step"],ev);meta["best_step"]=meta["step"];meta["best_key"]=list(key);meta["best_weights_hash"]=ev["weights_hash"]
 manifest=save_state(folder,m,opt,rng,meta)
 selected=fp32_model(torch.load(folder/"best.pt",map_location="cpu",weights_only=True)["weights"]);assert model_hash(selected)==meta["best_weights_hash"]
 if meta["best_step"]==0:selected_audit=base_audit
 elif time.time()<a.deadline-600:selected_audit=metric(selected,True)
 else:selected_audit=None
 done=a.stage>=6 or time.time()>=a.deadline-2700
 g=gates(selected_audit,base_audit) if selected_audit else {}
 report=dict(model="Lexia 24h Experimental",parameters=POINTER_PARAMS,stage=a.stage,source_sha=PARENT_SHA,source_weights=PARENT_WEIGHTS,tokenizer_sha=TOKENIZER_SHA,data_hash=dh,optimizer_seconds_segment=meta["optimizer_seconds"]-start_seconds,optimizer_seconds_total=meta["optimizer_seconds"],updates_segment=meta["step"]-start_step,updates_total=meta["step"],selected_dev_step=meta["best_step"],selected_weights_hash=meta["best_weights_hash"],state_sha=manifest["state_sha"],model_hash=manifest["model_hash"],optimizer_hash=manifest["optimizer_hash"],deadline=a.deadline,finished_at=int(time.time()),done=done,counts=meta["counts"],baseline=base_audit,heldout=selected_audit,gates=g,decision="candidate improved for review only" if g and all(g.values()) else "V8 retained; candidate not promoted",no_deployment=True)
 atomic_json(out/"segment-report.json",report)
 print("LEXIA24H_SEGMENT_REPORT",json.dumps(report,ensure_ascii=False),flush=True)
 if os.environ.get("GITHUB_OUTPUT"):
  with open(os.environ["GITHUB_OUTPUT"],"a") as f:f.write(f"done={str(done).lower()}\nstate_sha={manifest['state_sha']}\nstep={meta['step']}\n")
if __name__=="__main__":main()
