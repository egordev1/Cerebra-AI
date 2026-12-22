"""Lexia V5: true same-model plan then code, measured separately from raw direct code."""
import argparse,collections,random,json,time,shutil
from pathlib import Path
import torch
from .model import Model
from .tokenizer import ByteBPE,PAD
from .train import model_hash,sha,encode_dialog,dialog_batch,score,generate
from .continue_training import atomic_json,collate,last_only
from .v6_train import role_lm_row,role_batch,role_loss,answer_loss
from .v8_train import pair_batch,pair_loss,pair_eval,anchor_loss
from .expand20 import CONFIG20,PARAMS20
from .lexia_train import evaluate,save
from .lexia_v5_data import build_v5,plan_prompt,code_prompt
from .lexia_native import rec,param,RUT,ENT,LANGS,native_eval
from .lexia_sandbox import evaluate_code
V4_SHA="82e853e758db6e56f9a270e44242bae6fc564dba22387e7fe6d6f2bfe979cd98"
V4_WEIGHT_HASH="b0f3020950c4ed9a4836d2ee061f904dd17dab03242e978c0b3164eca04adbcd"
def pair_rows(a,b,dev):
    ret=[]
    for lg in LANGS:
        sa=param(a)[:4] if dev else param(a)[3:]
        sb=param(b)[:4] if dev else param(b)[3:]
        for x,y in zip(sa,sb):
            ra=rec(lg,x,RUT[4] if dev else ENT[3],"audit","unseen_constant")
            rb=rec(lg,y,RUT[4] if dev else ENT[3],"audit","unseen_constant")
            ret.append(([(ra["prompt"],ra["answer"])],[(rb["prompt"],rb["answer"])]))
    return ret
def evaluate_two_turn(m,tok,rows,allow_missing=False):
    """The first plan is actual generated text; feed that exact text into second call.
    No plan analysis, parser, repair, compiler feedback or answer synthesis.
    """
    out=[]
    for r in rows:
        first=generate(m,tok,plan_prompt(r),limit=64)
        final=generate(m,tok,code_prompt(r),prior=[(plan_prompt(r),first["text"])],limit=128)
        out.append(dict(language=r["lang"],kind=r["kind"],family=r["family"],prompt=r["prompt"],plan_prompt=plan_prompt(r),generated_plan=first,
                        code_prompt=code_prompt(r),raw=final["text"],generation=final,expected_code=r["answer"],tests=r["tests"]))
    for lg in LANGS:
        idx=[i for i,r in enumerate(rows) if r["lang"]==lg]
        try:res=native_eval([(out[i]["raw"],rows[i]) for i in idx],lg,allow_missing=allow_missing or lg=="csharp")
        except Exception as exc:
            if lg=="cpp":raise
            print("LEXIA_V5_CSHARP_PLAN_EVAL_INFRA_UNAVAILABLE",repr(exc),flush=True)
            res=[dict(syntax=False,compiled=False,passed=False,tests_passed=0,tests_total=len(rows[i]["tests"]),execution_available=False) for i in idx]
        for i,v in zip(idx,res):out[i].update(v)
    for r in out:r["passed"]=bool(r["passed"] and r["generation"]["valid_utf8"] and r["generation"]["ended"])
    def counts(rs):
        return dict(total=len(rs),passed=sum(x["passed"] for x in rs),syntax=sum(x["syntax"] for x in rs),compiled=sum(x.get("compiled",False) for x in rs),
                    tests_passed=sum(x["tests_passed"] for x in rs),tests_total=sum(x["tests_total"] for x in rs),execution_unavailable=sum(x.get("execution_available") is False for x in rs))
    return dict(**counts(out),by_language={lg:counts([x for x in out if x["language"]==lg]) for lg in LANGS},
                by_kind={k:counts([x for x in out if x["kind"]==k]) for k in ("unseen_family","unseen_constant")},rows=out)
def main():
    p=argparse.ArgumentParser();p.add_argument("--previous",required=True);p.add_argument("--out",required=True)
    p.add_argument("--min-seconds",type=float,default=1200);p.add_argument("--max-seconds",type=float,default=1500)
    p.add_argument("--max-steps",type=int,default=10000);p.add_argument("--eval-every",type=int,default=900)
    p.add_argument("--threads",type=int,default=2);p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    if not args.smoke and (args.min_seconds<1200 or args.max_seconds>1650 or not 300<=args.eval_every<=1000):raise ValueError("Production duration/validation bounds")
    if args.max_seconds<args.min_seconds or args.max_steps>15000:raise ValueError("Invalid bounds")
    torch.manual_seed(322);torch.set_num_threads(args.threads);torch.use_deterministic_algorithms(True,warn_only=True)
    prev=Path(args.previous).resolve();out=Path(args.out).resolve()
    if prev==out or out.exists() and any(out.iterdir()):raise ValueError("Use separate output directory")
    out.mkdir(parents=True,exist_ok=True)
    source=prev/"lexia20-v4-candidate.pt";assert sha(source)==V4_SHA
    th=sha(prev/"tokenizer.json");tok=ByteBPE.load(prev/"tokenizer.json");shutil.copy2(prev/"tokenizer.json",out/"tokenizer.json")
    ck=torch.load(source,map_location="cpu",weights_only=True);assert ck["format"]=="lexia20m-v1" and ck["config"]==CONFIG20 and ck["steps"]==6800
    m=Model(CONFIG20);m.load_state_dict(ck["weights"]);assert model_hash(m)==V4_WEIGHT_HASH and sum(z.numel() for z in m.parameters())==PARAMS20
    anchor=Model(CONFIG20);anchor.load_state_dict(ck["weights"]);anchor.eval();anchor.requires_grad_(False);del ck
    old,new,dialogues,od,oa,nd,na=build_v5()
    for name,value in [("train-replay",old),("train-compositional",new),("train-model-owned-dialogues",dialogues),("frozen-dev",od),("frozen-audit-stronger",oa),("fresh-dev",nd),("fresh-audit",na)]:
        atomic_json(out/(name+".json"),value)
    pdev=pair_rows(503,509,True);paudit=pair_rows(521,523,False)
    # Verify stronger heldout reference Python/C++ tests. C# actual compile/execute
    # infrastructure can be unavailable and is explicitly logged, never faked.
    for lg in LANGS:
        try:
            rows=[r for r in od+oa+nd+na if r["lang"]==lg];result=native_eval([(r["answer"],r) for r in rows],lg,allow_missing=(lg=="csharp"))
            if lg=="cpp":assert all(r["passed"] for r in result)
            print("LEXIA_V5_NATIVE_REFERENCE",lg,len(result),sum(r["passed"] for r in result),flush=True)
        except Exception as e:
            if lg=="cpp":raise
            print("LEXIA_V5_CSHARP_INFRA_UNAVAILABLE",repr(e),flush=True)
    for r in od+oa:
        if r["lang"]=="python":assert evaluate_code(r["answer"],r["tests"])["passed"]
    py=next(r for r in oa if r["family"]=="string_prefix" and "59" in r["answer"])
    assert not evaluate_code("def solve(s):\n    return s[:500:]",py["tests"])["passed"]
    rows_eval=nd+od
    if args.smoke:rows_eval=nd[:1]+od[:1]
    drows=[encode_dialog(tok,[(r["prompt"],r["answer"])]) for r in rows_eval]
    d_eval=[dialog_batch(drows,random.Random(322+i),4) for i in range(24)]
    def metric(mdl,final=False):
        a,b=(oa,na) if final else (od,nd)
        if args.smoke:a=a[:1];b=b[:1]
        return dict(frozen=evaluate(mdl,tok,a,allow_missing=args.smoke),fresh=evaluate(mdl,tok,b,allow_missing=args.smoke),plan_then_code=evaluate_two_turn(mdl,tok,b,allow_missing=args.smoke),
                    pairs=pair_eval(mdl,tok,paudit if final else pdev),nll=score(mdl,d_eval),weights_hash=model_hash(mdl))
    base_dev=metric(anchor);base_audit=metric(anchor,True)
    atomic_json(out/"baseline-dev.json",base_dev);atomic_json(out/"baseline-audit.json",base_audit);print("LEXIA_V5_BASELINE",json.dumps(base_audit,ensure_ascii=False),flush=True)
    bins=collections.defaultdict(list);fresh=collections.defaultdict(list);role=collections.defaultdict(list)
    for r in old:
        row=encode_dialog(tok,[(r["prompt"],r["answer"])])
        if row:bins[r["lang"]].append(row)
    for r in new:
        row=encode_dialog(tok,[(r["prompt"],r["answer"])])
        if row:fresh[r["lang"]].append(row)
        rr=role_lm_row(tok,[(r["prompt"],r["answer"])])
        if rr:role[r["lang"]].append(rr)
    dialogue_bins=collections.defaultdict(list);last_bins=collections.defaultdict(list);plan_bins=collections.defaultdict(list)
    for d in dialogues:
        row=encode_dialog(tok,d["turns"]);last=last_only(tok,d["turns"]);pr=encode_dialog(tok,d["turns"][:1])
        if row and last and pr:
            dialogue_bins[d["lang"]].append(row);last_bins[d["lang"]].append(last);plan_bins[d["lang"]].append(pr)
    assert all(dialogue_bins[lg] and last_bins[lg] and plan_bins[lg] for lg in LANGS)
    opt=torch.optim.AdamW(m.parameters(),lr=3.5e-5);rng=random.Random(322);steps=0;active=0.;curve=[];counts=collections.Counter();best=None;rank=None
    def meta():return dict(phase="coding",model="Synthesis Lexia V5",steps=6800+steps,tokens=sum(counts.values()),tokenizer_sha256=th,source_lexia_v4_sha=V4_WEIGHT_HASH,actual_optimizer_seconds=active)
    def native_pass(r):return sum(r["by_language"][l]["passed"] for l in LANGS)
    def native_compile(r):return sum(r["by_language"][l]["compiled"] for l in LANGS)
    while active<args.min_seconds and active<args.max_seconds and steps<args.max_steps:
        m.train();st=time.monotonic();opt.zero_grad(set_to_none=True)
        for g in opt.param_groups:g["lr"]=3.5e-5*(.4+.6*max(0.,1-active/max(1,args.min_seconds)))
        cycle=steps%10
        if cycle in (0,5):
            lg=rng.choice(list(LANGS));x,y=collate([rng.choice(fresh[lg]) for _ in range(4)]);obj=answer_loss(m,x,y);cat=lg+"_direct_code"
        elif cycle in (1,3,6,8,9):
            lg=rng.choice(list(LANGS));pool=dialogue_bins if cycle in (1,6) else last_bins if cycle in (3,8) else plan_bins
            x,y=collate([rng.choice(pool[lg]) for _ in range(4)]);obj=answer_loss(m,x,y);cat=lg+("_full_dialogue" if pool is dialogue_bins else "_plan_conditioned_code" if pool is last_bins else "_plan")
        else:
            lg=rng.choices(["csharp","cpp","python"],weights=[50,40,10],k=1)[0];x,y=collate([rng.choice(bins[lg]) for _ in range(4)]);obj=anchor_loss(m,anchor,x,y);cat=lg+"_anchor_replay"
        obj.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
        steps+=1;active+=time.monotonic()-st;counts[cat]+=int((y!=PAD).sum())
        if steps%100==0:print("LEXIA_V5_STEP",steps,"actual_optimizer_seconds",round(active,2),"loss",round(float(obj.detach()),4),flush=True)
        if steps%args.eval_every==0 or active>=args.min_seconds or steps>=args.max_steps:
            ev=metric(m);ev.update(step=steps,actual_optimizer_seconds=active)
            curve.append(ev);atomic_json(out/"intermediate.json",curve);print("LEXIA_V5_DEV",json.dumps(ev,ensure_ascii=False),flush=True)
            # Select on dev only; first require no loss of native dev successes if possible.
            key=(native_pass(ev["frozen"])>=native_pass(base_dev["frozen"]),native_pass(ev["plan_then_code"]),native_pass(ev["fresh"]),ev["plan_then_code"]["by_kind"]["unseen_family"]["passed"],native_pass(ev["frozen"]),native_compile(ev["fresh"]),-ev["nll"])
            if rank is None or key>rank:rank=key;best=steps;save(out/"lexia20-v5-candidate.pt",m,opt,meta())
    save(out/"lexia20-v5-last.pt",m,opt,meta())
    ck=torch.load(out/"lexia20-v5-candidate.pt",map_location="cpu",weights_only=True);assert ck["format"]=="lexia20m-v1";m.load_state_dict(ck["weights"])
    test=metric(m,True)
    gates=dict(frozen_native_no_regression=native_pass(test["frozen"])>=native_pass(base_audit["frozen"]),fresh_native_gain=native_pass(test["fresh"])>=native_pass(base_audit["fresh"]),plan_protocol_gain=native_pass(test["plan_then_code"])>native_pass(base_audit["plan_then_code"]),pair_ranking_preserved=test["pairs"]["both"]>=base_audit["pairs"]["both"],novel_family_gain=test["plan_then_code"]["by_kind"]["unseen_family"]["passed"]>base_audit["plan_then_code"]["by_kind"]["unseen_family"]["passed"],csharp_compile_no_regression=test["frozen"]["by_language"]["csharp"]["compiled"]>=base_audit["frozen"]["by_language"]["csharp"]["compiled"],actual_20m=active>=1200)
    report=dict(model="Synthesis Lexia V5",parameters=PARAMS20,config=CONFIG20,source_v4_weights_sha=V4_WEIGHT_HASH,source_checkpoint_sha=V4_SHA,
        tokenizer_sha256=th,replay_examples=len(old),composition_examples=len(new),two_turn_training_dialogues=len(dialogues),train_tokens=dict(counts),
        actual_optimizer_seconds=active,actual_optimizer_minutes=active/60,updates=steps,selected_dev_step=best,
        baseline=base_audit,heldout=test,gates=gates,decision="candidate improved for review only" if all(gates.values()) else "V4 diagnostic retained; V5 candidate not promoted",weights_hash=model_hash(m),smoke=args.smoke,no_deployment=True)
    atomic_json(out/"report.json",report);print("LEXIA_V5_FINAL_REPORT",json.dumps(report,ensure_ascii=False),flush=True)
if __name__=="__main__":main()
