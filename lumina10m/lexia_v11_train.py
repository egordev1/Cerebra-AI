"""Lexia V11: actual free-running model errors, native verified preference training and V8 preservation."""
import argparse,collections,random,json,time,shutil,re
from pathlib import Path
import torch
from torch.nn import functional as F
from .model import Model
from .tokenizer import ByteBPE,PAD
from .train import model_hash,sha,encode_dialog,dialog_batch,score
from .continue_training import atomic_json,collate
from .v6_train import role_lm_row,role_batch,role_loss,answer_loss
from .v8_train import pair_batch,pair_loss,pair_eval,anchor_loss,per_nll
from .expand20 import CONFIG20,PARAMS20
from .lexia_train import evaluate,save
from .lexia_v11_data import build_v11
from .lexia_span_alignment import aligned_row,aligned_batch,aligned_loss
from .lexia_pointer import PointerModel,POINTER_PARAMS,transfer,transfer_check,supervised_copy_loss
from .lexia_native import rec,param,RUT,ENT,LANGS,native_eval
from .lexia_sandbox import evaluate_code
V8_SHA="aad5b5e47c3303a2df466b74eb43eddd501c859c58af4fbd403f3cb0a3e7242c"
V8_WEIGHT_HASH="1332910610ab1589c49eb6e3fe463b2a3f2d538e5b41eea603b6d7fd56793147"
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
def focused_row(tok,r):
    answer=r["answer"].strip();row=encode_dialog(tok,[(r["prompt"],answer)])
    if not row:return None
    ids=tok.encode(answer);raw=answer.encode("utf-8")
    if b"".join(tok.bytes[i] for i in ids)!=raw:raise ValueError("Tokenizer reconstruction mismatch")
    # Byte-accurate span labels; ASCII code/identifiers and numeral copy targets.
    spans=[];sig=answer.find("{")
    if sig>=0:spans.append((0,len(answer[:sig].encode()),1.75,"signature"))
    for m in re.finditer(r"\d+",answer):
        lo=len(answer[:m.start()].encode());hi=len(answer[:m.end()].encode())
        spans.append((lo,hi,3.5,"literal"));spans.append((hi-1,hi,5.0,"last_digit"))
    names=r.get("args",[])
    if names:
        for m in re.finditer(r"\b(?:"+"|".join(re.escape(n) for n in names)+r")\b",answer):
            spans.append((len(answer[:m.start()].encode()),len(answer[:m.end()].encode()),3.0,"identifier"))
    for m in re.finditer(r"[+*/%<>=!&|?:-]+|[(){};,]",answer):
        spans.append((len(answer[:m.start()].encode()),len(answer[:m.end()].encode()),2.25,"operator"))
    weights=[];offset=0
    for i in ids:
        end=offset+len(tok.bytes[i]);weights.append(max([1.0]+[v for lo,hi,v,tag in spans if lo<end and hi>offset]));offset=end
    weights.append(1.75) # END is also a target, never omit a digit or semicolon.
    if r.get("kind")=="copy":weights=[max(v,3.) for v in weights]
    x,y=row;prefix=len(y)-len(weights);assert prefix>=0 and all(z==PAD for z in y[:prefix])
    return x,y,[0.]*prefix+weights
def focused_batch(rows,rng,n=4):
    rr=[rng.choice(rows) for _ in range(n)]
    x,y=collate([(r[0],r[1]) for r in rr]);w=torch.nn.utils.rnn.pad_sequence([torch.tensor(r[2],dtype=torch.float32) for r in rr],batch_first=True,padding_value=0)
    return x,y,w
def focused_loss(m,x,y,w):
    nll=F.cross_entropy(m(x).transpose(1,2),y,ignore_index=PAD,reduction="none")
    return ((nll*w).sum(1)/w.sum(1).clamp(min=1)).mean()
def diagnostic(rec):
    rows=[]
    for r in rec["rows"]:
        if r["language"]=="python":continue
        want=r["expected_code"];got=r["raw"]
        sn=lambda s:re.sub(r"\s+","",s.split("{",1)[0]) if "{" in s else ""
        exp=re.findall(r"(?<![A-Za-z0-9_])\d+(?![A-Za-z0-9_])",want);actual=re.findall(r"(?<![A-Za-z0-9_])\d+(?![A-Za-z0-9_])",got)
        rows.append(dict(language=r["language"],prompt=r["prompt"],signature_exact=bool(sn(got) and sn(got)==sn(want)),
                         has_literal=bool(exp),literal_sequence_exact=bool(exp and exp==actual),expected_literals=exp,generated_literals=actual))
    return dict(signature_exact=sum(x["signature_exact"] for x in rows),signature_total=len(rows),
                literal_sequence_exact=sum(x["literal_sequence_exact"] for x in rows),literal_total=sum(x["has_literal"] for x in rows),rows=rows)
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
    source=prev/"lexia20-v8-candidate.pt";assert sha(source)==V8_SHA
    th=sha(prev/"tokenizer.json");tok=ByteBPE.load(prev/"tokenizer.json");shutil.copy2(prev/"tokenizer.json",out/"tokenizer.json")
    ck=torch.load(source,map_location="cpu",weights_only=True);assert ck["format"]=="lexia20m-pointer-v1" and ck["config"]==CONFIG20 and ck["steps"]==13255
    m=PointerModel();m.load_state_dict(ck["weights"]);assert model_hash(m)==V8_WEIGHT_HASH and sum(z.numel() for z in m.parameters())==POINTER_PARAMS
    anchor=PointerModel();anchor.load_state_dict(ck["weights"]);anchor.eval();anchor.requires_grad_(False);del ck
    transfer_report=dict(exact_weight_copy=True,source=V8_WEIGHT_HASH,parameters=POINTER_PARAMS);assert model_hash(m)==model_hash(anchor);atomic_json(out/"pointer-transfer.json",transfer_report)
    old,new,copies,od,oa,nd,na,mine_sets,mining_stats=build_v11()
    for name,value in [("train-replay",old),("train-compositional",new),("train-exact-copy",copies),("train-mining-prompts",mine_sets),("frozen-dev",od),("frozen-audit-stronger",oa),("fresh-dev",nd),("fresh-audit",na)]:
        if not args.smoke or not name.startswith("train"):atomic_json(out/(name+".json"),value)
    pdev=pair_rows(6007,6017,True);paudit=pair_rows(6011,6029,False)
    # Verify stronger heldout reference Python/C++ tests. C# actual compile/execute
    # infrastructure can be unavailable and is explicitly logged, never faked.
    for lg in LANGS:
        try:
            rows=[r for r in od+oa+nd+na if r["lang"]==lg];result=native_eval([(r["answer"],r) for r in rows],lg,allow_missing=(lg=="csharp"))
            if lg=="cpp":assert all(r["passed"] for r in result)
            print("LEXIA_V11_NATIVE_REFERENCE",lg,len(result),sum(r["passed"] for r in result),flush=True)
        except Exception as e:
            if lg=="cpp":raise
            print("LEXIA_V11_CSHARP_INFRA_UNAVAILABLE",repr(e),flush=True)
    for r in od+oa:
        if r["lang"]=="python":assert evaluate_code(r["answer"],r["tests"])["passed"]
    py=next(r for r in oa if r["family"]=="string_prefix" and "59" in r["answer"])
    assert not evaluate_code("def solve(s):\n    return s[:500:]",py["tests"])["passed"]
    # Predeclared deterministic dev sampling only to bound CI overhead. Final audit uses all rows.
    rr=random.Random(808)
    dev_old=[]
    for lg in ("csharp","cpp","python"):
        subset=[r for r in od if r["lang"]==lg]
        dev_old.extend(rr.sample(subset,min(8,len(subset))))
    selected={r["prompt"] for r in dev_old}
    dev_old.extend(r for r in od[-20:] if r["prompt"] not in selected)
    rows_eval=nd+dev_old
    if args.smoke:rows_eval=nd[:1]+od[:1]
    drows=[encode_dialog(tok,[(r["prompt"],r["answer"])]) for r in rows_eval]
    d_eval=[dialog_batch(drows,random.Random(322+i),4) for i in range(24)]
    def metric(mdl,final=False):
        a,b=(oa,na) if final else (dev_old,nd)
        if args.smoke:a=a[:1];b=b[:1]
        frozen=evaluate(mdl,tok,a,allow_missing=args.smoke);fresh_eval=evaluate(mdl,tok,b,allow_missing=args.smoke)
        return dict(frozen=frozen,fresh=fresh_eval,copy_diagnostic=diagnostic(fresh_eval),frozen_copy_diagnostic=diagnostic(frozen),
                    pairs=pair_eval(mdl,tok,paudit if final else pdev),nll=score(mdl,d_eval),weights_hash=model_hash(mdl))
    base_dev=metric(anchor);base_audit=metric(anchor,True)
    atomic_json(out/"baseline-dev.json",base_dev);atomic_json(out/"baseline-audit.json",base_audit);print("LEXIA_V11_BASELINE",json.dumps(base_audit,ensure_ascii=False),flush=True)
    bins=collections.defaultdict(list)
    for r in old:
        row=encode_dialog(tok,[(r["prompt"],r["answer"])])
        if row:bins[r["lang"]].append(row)
    focused_copy=collections.defaultdict(list)
    for r in copies:
        z=aligned_row(tok,r)
        if z:focused_copy[r["lang"]].append(z)
    assert all(focused_copy[lg] for lg in LANGS)
    tokenization={k:[dict(id=i,bytes=tok.bytes[i].decode("utf-8",errors="replace")) for i in tok.encode(k)] for k in ("131","233","523","521","509","left","right","velocity")}
    atomic_json(out/"tokenization.json",tokenization);print("LEXIA_V11_TOKENIZATION",json.dumps(tokenization),flush=True)
    grammar_bins=collections.defaultdict(list)
    for r in new:
        z=aligned_row(tok,r)
        if z:grammar_bins[(r["lang"],len(r["ast_shape"])<=32)].append(z)
    assert all(grammar_bins[(lg,short)] for lg in LANGS for short in (True,False))
    atomic_json(out/"mining-stats.json",mining_stats)
    pref=collections.defaultdict(list);mine_reports=[]
    def mine(stage,mdl):
        # Greedy raw generations from the actual own model; no token repair or external solver.
        # All selected prompts are from train only and frozen dev/audit are excluded upstream.
        subset=mine_sets[stage]
        if args.smoke:subset=[r for r in subset if r["lang"]=="cpp"][:8]
        for lg in LANGS:
            refs=[r for r in subset if r["lang"]==lg]
            if not refs:continue
            checked=native_eval([(r["answer"],r) for r in refs],lg,allow_missing=args.smoke)
            assert all(q["compiled"] and q["passed"] and q["execution_available"] for q in checked)
        observed=evaluate(mdl,tok,subset,allow_missing=args.smoke)
        assert observed["execution_unavailable"]==0
        added=collections.Counter()
        for src,row in zip(subset,observed["rows"]):
            assert src["prompt"]==row["prompt"]
            # Reject only actual grammar/test failures, not merely alternate formatting
            # or missing END when all native assertions happen to pass.
            failed_native=(not row["compiled"] or row["tests_passed"]<row["tests_total"])
            raw=row["raw"].strip()
            if not failed_native or not raw or not row["generation"]["valid_utf8"] or raw==src["answer"].strip():continue
            pos=encode_dialog(tok,[(src["prompt"],src["answer"])])
            neg=encode_dialog(tok,[(src["prompt"],raw)])
            if not pos or not neg:continue
            x,y=collate([pos,neg])
            with torch.no_grad():
                v=per_nll(anchor(x),y)
                gap=float(v[1]-v[0])
            pref[src["lang"]].append((pos,neg,gap))
            added[src["lang"]]+=1
        report=dict(stage=stage+1,model_hash=model_hash(mdl),generated=len(subset),compiled=observed["compiled"],fully_correct=observed["passed"],assertions_passed=observed["tests_passed"],assertions_total=observed["tests_total"],rejected_added=dict(added),evaluation=observed)
        mine_reports.append(report);atomic_json(out/"mined-training-errors.json",mine_reports)
        print("LEXIA_V11_MINING",json.dumps({k:v for k,v in report.items() if k!="evaluation"}),flush=True)
        assert sum(added.values())>=1 if args.smoke else all(added[lg]>=12 for lg in LANGS)
    mine(0,m)
    def preference_loss(mdl,lg,rng):
        selected=[rng.choice(pref[lg]) for _ in range(2)]
        x,y=collate([row for pos,neg,_ in selected for row in (pos,neg)])
        nll=per_nll(mdl(x),y).reshape(-1,2)
        pos=nll[:,0];neg=nll[:,1]
        ref=torch.tensor([z[2] for z in selected],dtype=pos.dtype,device=pos.device)
        # Length-normalized DPO margin against frozen own V8. Positive CE keeps syntax
        # and absolute likelihood from degrading. No inference-time intervention.
        gap=neg-pos;dpo=F.softplus(-4.0*(gap-ref)).mean()
        return x,y,pos.mean()+.40*dpo,float(gap.detach().mean())
    base_params=[];pointer_params=[]
    for name,p in m.named_parameters():
        (pointer_params if name.startswith("copy_") else base_params).append(p)
    for p in base_params:p.requires_grad_(True)
    opt=torch.optim.AdamW([{"params":pointer_params,"lr":3e-5},{"params":base_params,"lr":2.5e-5}]);rng=random.Random(707);steps=0;active=0.;curve=[];counts=collections.Counter();best=None;rank=None;copy_targets=0
    def save_pointer(path,m,opt,metadata):
        tmp=path.with_suffix(".tmp")
        torch.save(dict(format="lexia20m-pointer-v1",weights=m.state_dict(),optimizer={} if args.smoke else opt.state_dict(),config=CONFIG20,pointer_dim=64,parameters=POINTER_PARAMS,**metadata),tmp)
        tmp.replace(path)
    def meta():return dict(phase="coding",model="Synthesis Lexia V11",steps=13255+steps,tokens=sum(counts.values()),tokenizer_sha256=th,source_lexia_v8_sha=V8_WEIGHT_HASH,actual_optimizer_seconds=active)
    def native_pass(r):return sum(r["by_language"][l]["passed"] for l in LANGS)
    def native_compile(r):return sum(r["by_language"][l]["compiled"] for l in LANGS)
    while active<args.min_seconds and active<args.max_seconds and steps<args.max_steps:
        if len(mine_reports)==1 and (active>=.5*args.min_seconds or args.smoke and steps==1):mine(1,m)
        m.train();st=time.monotonic();opt.zero_grad(set_to_none=True)
        decay=.4+.6*max(0.,1-active/max(1,args.min_seconds))
        opt.param_groups[0]["lr"]=3e-5*decay
        opt.param_groups[1]["lr"]=2.5e-5*decay
        cycle=steps%10
        if cycle in (0,2,5,8):
            lg=rng.choice(["cpp"] if args.smoke else list(LANGS));x,y,obj,gap=preference_loss(m,lg,rng);cat=lg+"_actual_error_preference"
        elif cycle in (1,6):
            lg=rng.choice(list(LANGS));short=active<.3*args.min_seconds or rng.random()<.5
            x,y,w,a=aligned_batch(grammar_bins[(lg,short)],rng,n=3);obj,stat=aligned_loss(m,x,y,w,a);copy_targets+=stat["positive"];cat=lg+"_direct_grammar"
        elif cycle==3:
            lg=rng.choice(list(LANGS));x,y,w,a=aligned_batch(focused_copy[lg],rng);obj,stat=aligned_loss(m,x,y,w,a);copy_targets+=stat["positive"];cat=lg+"_exact_copy"
        else:
            lg=rng.choices(["csharp","cpp","python"],weights=[45,40,15],k=1)[0];x,y=collate([rng.choice(bins[lg]) for _ in range(4)]);obj=anchor_loss(m,anchor,x,y);cat=lg+"_anchor_replay"
        obj.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
        steps+=1;active+=time.monotonic()-st;counts[cat]+=int((y!=PAD).sum())
        if steps%100==0:print("LEXIA_V11_STEP",steps,"actual_optimizer_seconds",round(active,2),"loss",round(float(obj.detach()),4),"supervised_copy_targets",copy_targets,flush=True)
        if steps%args.eval_every==0 or active>=args.min_seconds or steps>=args.max_steps:
            ev=metric(m);ev.update(step=steps,actual_optimizer_seconds=active)
            curve.append(ev);atomic_json(out/"intermediate.json",curve);print("LEXIA_V11_DEV",json.dumps(ev,ensure_ascii=False),flush=True)
            # Select on dev only; first require no loss of native dev successes if possible.
            key=(native_pass(ev["frozen"])>=native_pass(base_dev["frozen"]),ev["fresh"]["by_kind"]["unseen_family"]["passed"],native_pass(ev["fresh"]),ev["copy_diagnostic"]["signature_exact"],ev["copy_diagnostic"]["literal_sequence_exact"],native_pass(ev["frozen"]),-ev["nll"])
            if rank is None or key>rank:rank=key;best=steps;save_pointer(out/"lexia20-v11-candidate.pt",m,opt,meta())
    if not args.smoke:save_pointer(out/"lexia20-v11-last.pt",m,opt,meta())
    ck=torch.load(out/"lexia20-v11-candidate.pt",map_location="cpu",weights_only=True);assert ck["format"]=="lexia20m-pointer-v1";m.load_state_dict(ck["weights"])
    test=metric(m,True)
    gates=dict(frozen_native_no_regression=native_pass(test["frozen"])>=native_pass(base_audit["frozen"]),fresh_native_gain=native_pass(test["fresh"])>native_pass(base_audit["fresh"]),pair_ranking_preserved=test["pairs"]["both"]>=base_audit["pairs"]["both"],novel_family_gain=test["fresh"]["by_kind"]["unseen_family"]["passed"]>base_audit["fresh"]["by_kind"]["unseen_family"]["passed"],csharp_compile_no_regression=test["frozen"]["by_language"]["csharp"]["compiled"]>=base_audit["frozen"]["by_language"]["csharp"]["compiled"],actual_20m=active>=1200,previous_v8_named_preserved=all(next((q["passed"] for q in test["frozen"]["rows"] if q["prompt"]==r["prompt"]),False) for r in base_audit["frozen"]["rows"] if r["passed"] and "flux_7" in r["prompt"]),fresh_signature_no_regression=test["copy_diagnostic"]["signature_exact"]>=base_audit["copy_diagnostic"]["signature_exact"],native_execution_available=test["frozen"]["execution_unavailable"]==test["fresh"]["execution_unavailable"]==0)
    report=dict(model="Synthesis Lexia V11",parameters=POINTER_PARAMS,architecture="own learned causal pointer mixture, native-verified actual-error length-normalized DPO plus positive CE and V8 alignment replay",transfer=transfer_report,supervised_copy_targets=copy_targets,config=CONFIG20,source_v8_weights_sha=V8_WEIGHT_HASH,source_checkpoint_sha=V8_SHA,
        tokenizer_sha256=th,replay_examples=len(old),composition_examples=len(new),mining_stats=mining_stats,mining_reports=[{k:v for k,v in x.items() if k!="evaluation"} for x in mine_reports],preference_pairs={lg:len(rows) for lg,rows in pref.items()},exact_copy_tasks=len(copies),tokenization=tokenization,train_tokens=dict(counts),
        actual_optimizer_seconds=active,actual_optimizer_minutes=active/60,updates=steps,selected_dev_step=best,
        baseline=base_audit,heldout=test,gates=gates,decision="candidate improved for review only" if all(gates.values()) else "V8 diagnostic retained; V11 candidate not promoted",weights_hash=model_hash(m),smoke=args.smoke,no_deployment=True)
    atomic_json(out/"report.json",report);print("LEXIA_V11_FINAL_REPORT",json.dumps(report,ensure_ascii=False),flush=True)
if __name__=="__main__":main()
