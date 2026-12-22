"""Lexia V4: own structured semantic plan/expression multi-task training, direct generated-code evaluation."""
import argparse,collections,random,json,time,shutil
from pathlib import Path
import torch
from .model import Model
from .tokenizer import ByteBPE,PAD
from .train import model_hash,sha,encode_dialog,dialog_batch,score
from .continue_training import atomic_json,collate
from .v6_train import role_lm_row,role_batch,role_loss,answer_loss
from .v8_train import pair_batch,pair_loss,pair_eval,anchor_loss
from .expand20 import CONFIG20,PARAMS20
from .lexia_train import evaluate,save
from .lexia_v4_data import build_v4
from .lexia_native import rec,param,RUT,ENT,LANGS,native_eval
from .lexia_sandbox import evaluate_code
V2_SHA="2ae3df60ba72543140141dcb204887e6b7ec6b4c8cc5e6647149c4c678b5e909"
V2_WEIGHT_HASH="dfedec4b71404405c176a51531eba428fd8639d8972bbbf8a4efdc9085083d73"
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
def main():
    p=argparse.ArgumentParser();p.add_argument("--previous",required=True);p.add_argument("--out",required=True)
    p.add_argument("--min-seconds",type=float,default=1200);p.add_argument("--max-seconds",type=float,default=1500)
    p.add_argument("--max-steps",type=int,default=10000);p.add_argument("--eval-every",type=int,default=700)
    p.add_argument("--threads",type=int,default=2);p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    if not args.smoke and (args.min_seconds<1200 or args.max_seconds>1650 or not 300<=args.eval_every<=1000):raise ValueError("Production duration/validation bounds")
    if args.max_seconds<args.min_seconds or args.max_steps>15000:raise ValueError("Invalid bounds")
    torch.manual_seed(322);torch.set_num_threads(args.threads);torch.use_deterministic_algorithms(True,warn_only=True)
    prev=Path(args.previous).resolve();out=Path(args.out).resolve()
    if prev==out or out.exists() and any(out.iterdir()):raise ValueError("Use separate output directory")
    out.mkdir(parents=True,exist_ok=True)
    source=prev/"lexia20-v2-candidate.pt";assert sha(source)==V2_SHA
    th=sha(prev/"tokenizer.json");tok=ByteBPE.load(prev/"tokenizer.json");shutil.copy2(prev/"tokenizer.json",out/"tokenizer.json")
    ck=torch.load(source,map_location="cpu",weights_only=True);assert ck["format"]=="lexia20m-v1" and ck["config"]==CONFIG20 and ck["steps"]==4000
    m=Model(CONFIG20);m.load_state_dict(ck["weights"]);assert model_hash(m)==V2_WEIGHT_HASH and sum(z.numel() for z in m.parameters())==PARAMS20
    anchor=Model(CONFIG20);anchor.load_state_dict(ck["weights"]);anchor.eval();anchor.requires_grad_(False);del ck
    old,new,aux,od,oa,nd,na=build_v4()
    for name,value in [("train-replay",old),("train-compositional",new),("train-auxiliary-plans",aux),("frozen-dev",od),("frozen-audit-stronger",oa),("fresh-dev",nd),("fresh-audit",na)]:
        atomic_json(out/(name+".json"),value)
    pdev=pair_rows(211,223,True);paudit=pair_rows(227,233,False)
    # Verify stronger heldout reference Python/C++ tests. C# actual compile/execute
    # infrastructure can be unavailable and is explicitly logged, never faked.
    for lg in LANGS:
        try:
            rows=[r for r in od+oa+nd+na if r["lang"]==lg];result=native_eval([(r["answer"],r) for r in rows],lg,allow_missing=(lg=="csharp"))
            if lg=="cpp":assert all(r["passed"] for r in result)
            print("LEXIA_V4_NATIVE_REFERENCE",lg,len(result),sum(r["passed"] for r in result),flush=True)
        except Exception as e:
            if lg=="cpp":raise
            print("LEXIA_V4_CSHARP_INFRA_UNAVAILABLE",repr(e),flush=True)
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
        return dict(frozen=evaluate(mdl,tok,a,allow_missing=args.smoke),fresh=evaluate(mdl,tok,b,allow_missing=args.smoke),
                    pairs=pair_eval(mdl,tok,paudit if final else pdev),nll=score(mdl,d_eval),weights_hash=model_hash(mdl))
    base_dev=metric(anchor);base_audit=metric(anchor,True)
    atomic_json(out/"baseline-dev.json",base_dev);atomic_json(out/"baseline-audit.json",base_audit);print("LEXIA_V4_BASELINE",json.dumps(base_audit,ensure_ascii=False),flush=True)
    bins=collections.defaultdict(list);fresh=collections.defaultdict(list);role=collections.defaultdict(list)
    for r in old:
        row=encode_dialog(tok,[(r["prompt"],r["answer"])])
        if row:bins[r["lang"]].append(row)
    for r in new:
        row=encode_dialog(tok,[(r["prompt"],r["answer"])])
        if row:fresh[r["lang"]].append(row)
        rr=role_lm_row(tok,[(r["prompt"],r["answer"])])
        if rr:role[r["lang"]].append(rr)
    auxbins=collections.defaultdict(list)
    for r in aux:
        row=encode_dialog(tok,[(r["prompt"],r["answer"])])
        if row:auxbins[(r["lang"],r["kind"])].append(row)
    assert all(auxbins[(lg,kind)] for lg in LANGS for kind in ("plan","expression","serialize","copy"))
    opt=torch.optim.AdamW(m.parameters(),lr=3.5e-5);rng=random.Random(322);steps=0;active=0.;curve=[];counts=collections.Counter();best=None;rank=None
    def meta():return dict(phase="coding",model="Synthesis Lexia V4",steps=4000+steps,tokens=sum(counts.values()),tokenizer_sha256=th,source_lexia_v2_sha=V2_WEIGHT_HASH,actual_optimizer_seconds=active)
    def native_pass(r):return sum(r["by_language"][l]["passed"] for l in LANGS)
    def native_compile(r):return sum(r["by_language"][l]["compiled"] for l in LANGS)
    while active<args.min_seconds and active<args.max_seconds and steps<args.max_steps:
        m.train();st=time.monotonic();opt.zero_grad(set_to_none=True)
        for g in opt.param_groups:g["lr"]=3.5e-5*(.4+.6*max(0.,1-active/max(1,args.min_seconds)))
        cycle=steps%10
        if cycle in (0,3,6):
            lg=rng.choices(list(LANGS),weights=[55,45],k=1)[0]
            x,y=collate([rng.choice(fresh[lg]) for _ in range(4)]);obj=answer_loss(m,x,y);cat=lg+"_direct_code"
        elif cycle in (1,4,7,9):
            lg=rng.choices(list(LANGS),weights=[55,45],k=1)[0]
            kind=rng.choices(["plan","expression","serialize","copy"],weights=[30,25,35,10],k=1)[0]
            x,y=collate([rng.choice(auxbins[(lg,kind)]) for _ in range(4)]);obj=answer_loss(m,x,y);cat=lg+"_aux_"+kind
        else:
            lg=rng.choices(["csharp","cpp","python"],weights=[50,40,10],k=1)[0];x,y=collate([rng.choice(bins[lg]) for _ in range(4)]);obj=anchor_loss(m,anchor,x,y);cat=lg+"_anchor_replay"
        obj.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
        steps+=1;active+=time.monotonic()-st;counts[cat]+=int((y!=PAD).sum())
        if steps%100==0:print("LEXIA_V4_STEP",steps,"actual_optimizer_seconds",round(active,2),"loss",round(float(obj.detach()),4),flush=True)
        if steps%args.eval_every==0 or active>=args.min_seconds or steps>=args.max_steps:
            ev=metric(m);ev.update(step=steps,actual_optimizer_seconds=active)
            curve.append(ev);atomic_json(out/"intermediate.json",curve);print("LEXIA_V4_DEV",json.dumps(ev,ensure_ascii=False),flush=True)
            # Select on dev only; first require no loss of native dev successes if possible.
            key=(native_pass(ev["frozen"])>=native_pass(base_dev["frozen"]),native_pass(ev["fresh"]),ev["fresh"]["by_kind"]["unseen_family"]["passed"],ev["frozen"]["by_language"]["csharp"]["compiled"],native_pass(ev["frozen"]),ev["pairs"]["both"],native_compile(ev["fresh"]),-ev["nll"])
            if rank is None or key>rank:rank=key;best=steps;save(out/"lexia20-v4-candidate.pt",m,opt,meta())
    save(out/"lexia20-v4-last.pt",m,opt,meta())
    ck=torch.load(out/"lexia20-v4-candidate.pt",map_location="cpu",weights_only=True);assert ck["format"]=="lexia20m-v1";m.load_state_dict(ck["weights"])
    test=metric(m,True)
    gates=dict(frozen_native_no_regression=native_pass(test["frozen"])>=native_pass(base_audit["frozen"]),fresh_native_gain=native_pass(test["fresh"])>native_pass(base_audit["fresh"]),pair_ranking_preserved=test["pairs"]["both"]>=base_audit["pairs"]["both"],novel_family_gain=test["fresh"]["by_kind"]["unseen_family"]["passed"]>base_audit["fresh"]["by_kind"]["unseen_family"]["passed"],csharp_compile_no_regression=test["frozen"]["by_language"]["csharp"]["compiled"]>=base_audit["frozen"]["by_language"]["csharp"]["compiled"],actual_20m=active>=1200)
    report=dict(model="Synthesis Lexia V4",parameters=PARAMS20,config=CONFIG20,source_v2_weights_sha=V2_WEIGHT_HASH,source_checkpoint_sha=V2_SHA,
        tokenizer_sha256=th,replay_examples=len(old),composition_examples=len(new),auxiliary_plan_tasks=len(aux),train_tokens=dict(counts),
        actual_optimizer_seconds=active,actual_optimizer_minutes=active/60,updates=steps,selected_dev_step=best,
        baseline=base_audit,heldout=test,gates=gates,decision="candidate improved for review only" if all(gates.values()) else "V2 retained; V4 candidate not promoted",weights_hash=model_hash(m),smoke=args.smoke,no_deployment=True)
    atomic_json(out/"report.json",report);print("LEXIA_V4_FINAL_REPORT",json.dumps(report,ensure_ascii=False),flush=True)
if __name__=="__main__":main()
