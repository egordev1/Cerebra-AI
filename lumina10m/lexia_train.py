"""Synthesis Lexia: separate own coding model, 19,969,600 parameters.
Primary languages C#/C++ (restricted pure scalar functions), auxiliary Python.
No external models/data; generated native code compiled only after safe grammar validation.
"""
import argparse,collections,hashlib,json,random,time,shutil,subprocess
from pathlib import Path
import torch
from .model import Model
from .tokenizer import ByteBPE,PAD
from .train import model_hash,sha,encode_dialog,dialog_batch,score,generate
from .continue_training import atomic_json,last_only,collate,load_previous
from .v6_train import role_lm_row,role_batch,role_loss,answer_loss
from .v7_train import V6_FILE,V6_HASH
from .expand20 import CONFIG20,PARAMS20,expand,groups,parity
from .lexia_data import build as build_py
from .lexia_native import build_native,native_eval,LANGS
from .lexia_sandbox import evaluate_code
def save(path,m,opt,metadata):
    temp=path.with_suffix(".tmp")
    torch.save(dict(format="lexia20m-v1",weights=m.state_dict(),optimizer=opt.state_dict(),config=CONFIG20,**metadata),temp)
    temp.replace(path)
def evaluate(m,tok,rows,allow_missing=False):
    m.eval();output=[]
    for r in rows:
        a=generate(m,tok,r["prompt"],limit=128)
        output.append(dict(language=r.get("lang","python"),kind=r["kind"],family=r["family"],prompt=r["prompt"],raw=a["text"],generation=a,expected_code=r["answer"],tests=r["tests"]))
    for lang in LANGS:
        idx=[i for i,r in enumerate(rows) if r.get("lang")==lang]
        try:
            tests=native_eval([(output[i]["raw"],rows[i]) for i in idx],lang,allow_missing=(allow_missing or lang=="csharp"))
        except (RuntimeError,subprocess.TimeoutExpired) as exc:
            if lang!="csharp":raise
            print("LEXIA_CSHARP_EVAL_UNAVAILABLE",str(exc),flush=True)
            from .lexia_native import validate
            tests=[]
            for i in idx:
                try:validate(output[i]["raw"],rows[i]);syntax=True
                except (ValueError,TypeError,KeyError,RecursionError):syntax=False
                tests.append(dict(syntax=syntax,compiled=False,passed=False,tests_passed=0,tests_total=len(rows[i]["tests"]),execution_available=False))
        for i,x in zip(idx,tests):output[i].update(x)
    for i,r in enumerate(rows):
        if r.get("lang","python")=="python":output[i].update(evaluate_code(output[i]["raw"],r["tests"]))
    # Reject truncated or invalid byte sequences even if prefix happened to pass.
    for r in output:r["passed"]=bool(r["passed"] and r["generation"]["valid_utf8"] and r["generation"]["ended"])
    def counts(rs):
        return dict(total=len(rs),passed=sum(x["passed"] for x in rs),syntax=sum(x["syntax"] for x in rs),compiled=sum(x.get("compiled",x.get("safe",False)) for x in rs),
                    tests_passed=sum(x["tests_passed"] for x in rs),tests_total=sum(x["tests_total"] for x in rs),execution_unavailable=sum(x.get("execution_available") is False for x in rs))
    return dict(**counts(output),by_language={lg:counts([x for x in output if x["language"]==lg]) for lg in ("csharp","cpp","python")},
                by_kind={k:counts([x for x in output if x["kind"]==k]) for k in ("unseen_constant","unseen_family")},rows=output)
def main():
    p=argparse.ArgumentParser();p.add_argument("--previous",required=True);p.add_argument("--out",required=True)
    p.add_argument("--min-seconds",type=float,default=1200);p.add_argument("--max-seconds",type=float,default=1500)
    p.add_argument("--max-steps",type=int,default=16000);p.add_argument("--eval-every",type=int,default=800)
    p.add_argument("--batch",type=int,default=4);p.add_argument("--threads",type=int,default=2);p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    if not a.smoke and (a.min_seconds<1200 or a.max_seconds>1650 or not 400<=a.eval_every<=1200):raise ValueError("Production duration/validation bounds")
    if a.max_seconds<a.min_seconds or a.max_steps>20000 or a.batch!=4:raise ValueError("Invalid bounds")
    torch.manual_seed(301);torch.set_num_threads(a.threads);torch.use_deterministic_algorithms(True,warn_only=True)
    prev=Path(a.previous).resolve();out=Path(a.out).resolve()
    if prev==out or out.exists() and any(out.iterdir()):raise ValueError("Use separate output directory")
    out.mkdir(parents=True,exist_ok=True)
    source=prev/"candidate-dialog.pt";th=sha(prev/"tokenizer.json");tok=ByteBPE.load(prev/"tokenizer.json")
    assert sha(source)==V6_FILE
    shutil.copy2(prev/"tokenizer.json",out/"tokenizer.json")
    old=Model();ck=load_previous(source,th,"dialog");old.load_state_dict(ck["weights"]);assert model_hash(old)==V6_HASH and ck["steps"]==450;del ck
    m=expand(old);transfer=parity(old,m,tok);assert sum(z.numel() for z in m.parameters())==PARAMS20
    atomic_json(out/"transfer.json",transfer);print("LEXIA_TRANSFER",json.dumps(transfer),flush=True)
    t,d,audit=build_native();pt,pd,pa=build_py()
    # Python auxiliary; both native languages receive equal primary weights.
    for r in pt+pd+pa:r["lang"]="python"
    train=t+pt;dev=d+pd[:4];final=audit+pa
    for name,rows in [("train",train),("dev",dev),("audit",final)]:atomic_json(out/(name+"-tasks.json"),rows)
    # Verify reference solutions independently using actual compilers and safe Python execution.
    for lg in LANGS:
        rows=[r for r in d+audit if r["lang"]==lg];items=[(r["answer"],r) for r in rows]
        try:
            result=native_eval(items,lg,allow_missing=(a.smoke or lg=="csharp"))
            if lg=="cpp":assert all(r["passed"] for r in result),("Reference native test failed",lg,result)
            elif not all(r["passed"] for r in result):print("LEXIA_CSHARP_REFERENCE_EXEC_UNAVAILABLE",flush=True)
        except (RuntimeError,subprocess.TimeoutExpired) as exc:
            if lg=="cpp":raise
            print("LEXIA_CSHARP_REFERENCE_INFRA_UNAVAILABLE",str(exc),flush=True)
    for r in pd+pa:assert evaluate_code(r["answer"],r["tests"])["passed"]
    baseline=evaluate(old,tok,final,allow_missing=a.smoke) if not a.smoke else evaluate(old,tok,dev[:2],allow_missing=True)
    atomic_json(out/"baseline.json",baseline);print("LEXIA_BASELINE",json.dumps(baseline,ensure_ascii=False),flush=True);del old
    train_by=collections.defaultdict(list);role_by=collections.defaultdict(list)
    for r in train:
        dialog=[(r["prompt"],r["answer"])]
        row=encode_dialog(tok,dialog);role=role_lm_row(tok,dialog)
        if row and role:train_by[r["lang"]].append(row);role_by[r["lang"]].append(role)
    dv=[encode_dialog(tok,[(r["prompt"],r["answer"])]) for r in dev];d_eval=[dialog_batch(dv,random.Random(301+i),4) for i in range(24)]
    inherited,new=groups(m)
    for pp in inherited:pp.requires_grad_(False)
    opt=torch.optim.AdamW([{"params":new,"lr":1e-4},{"params":inherited,"lr":0.0}]);rng=random.Random(301);steps=0;active=0.;curve=[];counts=collections.Counter();best=None;rank=None
    def meta():
        return dict(phase="coding",model="Synthesis Lexia",steps=steps,tokens=sum(counts.values()),tokenizer_sha256=th,source_v6_dialog_sha=V6_HASH,actual_optimizer_seconds=active)
    while active<a.min_seconds and active<a.max_seconds and steps<a.max_steps:
        m.train();st=time.monotonic();opt.zero_grad(set_to_none=True)
        warm=active<min(180,a.min_seconds*.15)
        if not warm:
            for pp in inherited:pp.requires_grad_(True)
        decay=.35+.65*max(0.,1-active/max(1,a.min_seconds))
        opt.param_groups[0]["lr"]=1.2e-4*decay
        opt.param_groups[1]["lr"]=0.0 if warm else 3e-5*decay
        lang=rng.choices(["csharp","cpp","python"],weights=[35,55,10],k=1)[0]
        if steps%5==0:x,y,w=role_batch(role_by[lang],rng,a.batch);obj=role_loss(m,x,y,w);counts[lang+"_role"]+=int((w>0).sum())
        else:x,y=collate([rng.choice(train_by[lang]) for _ in range(a.batch)]);obj=answer_loss(m,x,y);counts[lang+"_answer"]+=int((y!=PAD).sum())
        obj.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
        active+=time.monotonic()-st;steps+=1
        if steps%100==0:print("LEXIA_STEP",steps,"actual_optimizer_seconds",round(active,2),"loss",round(float(obj.detach()),4),flush=True)
        if steps%a.eval_every==0 or active>=a.min_seconds or steps>=a.max_steps:
            ev=evaluate(m,tok,dev if not a.smoke else dev[:2],allow_missing=a.smoke);nll=score(m,d_eval)
            ev.update(step=steps,actual_optimizer_seconds=active,heldout_nll=nll,weights_sha=model_hash(m))
            curve.append(ev);atomic_json(out/"intermediate.json",curve);print("LEXIA_DEV",json.dumps(ev,ensure_ascii=False),flush=True)
            native_pass=sum(ev["by_language"][l]["passed"] for l in LANGS);native_comp=sum(ev["by_language"][l]["compiled"] for l in LANGS)
            key=(native_pass,native_comp,ev["passed"],-nll)
            if rank is None or key>rank:
                rank=key;best=steps;save(out/"lexia20-candidate.pt",m,opt,meta())
    save(out/"lexia20-last.pt",m,opt,meta())
    ck=torch.load(out/"lexia20-candidate.pt",map_location="cpu",weights_only=True);assert ck["format"]=="lexia20m-v1" and ck["config"]==CONFIG20;m.load_state_dict(ck["weights"])
    test=evaluate(m,tok,final if not a.smoke else dev[:2],allow_missing=a.smoke)
    report=dict(model="Synthesis Lexia",parameters=PARAMS20,config=CONFIG20,own_source=V6_HASH,transfer=transfer,tokenizer_sha256=th,
         train_examples={k:len(v) for k,v in train_by.items()},train_tokens=dict(counts),actual_optimizer_seconds=active,actual_optimizer_minutes=active/60,
         updates=steps,selected_dev_step=best,baseline=baseline,heldout=test,weights_hash=model_hash(m),
         scope="Restricted pure scalar C#/C++ functions plus auxiliary Python, not general code generation. Original templates; no third-party model/code.",
         smoke=a.smoke,no_deployment=True)
    atomic_json(out/"report.json",report);print("LEXIA_FINAL_REPORT",json.dumps(report,ensure_ascii=False),flush=True)
if __name__=="__main__":main()
