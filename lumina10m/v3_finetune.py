"""Conservative V3 fine-tune FROM THE ORIGINAL BEST OWN DIALOGUE WEIGHTS.

Step zero is an explicit immutable rollback. Select a candidate only on development
checks and validation NLL; audit the sole selected candidate once after selection.
Never substitute canned answers at inference.
"""
import argparse, collections, hashlib, json, math, random, re, shutil, time
from pathlib import Path
import torch
from torch.nn import functional as F
from .model import Model,CONFIG
from .tokenizer import ByteBPE,PAD,USER,BOT,END
from .train import sha,model_hash,corpus,get_dialogues,encode_dialog,text_batch,dialog_batch,score,checkpoint,generate
from .continue_training import (DEV,AUDIT,KNOWN,probe,fresh_audit,frozen_questions,norm,
                                last_only,collate,atomic_json,load_previous)
from .heldout import CASES, audit as overlap_audit, normalized as audit_norm

EXPECTED_DIALOG_HASH="13ed2f96df62599adf4e86e4e0f7c15b673ffa716cadd8b7c991ddb257e0d572"
ACTUAL_KNOWN={"Привет":r"привет|здравств","Как тебя зовут?":r"lumina|лумина","Что изучает оптика?":r"свет"}
def known_probes(m,tok):
    rows={}
    for q,r in ACTUAL_KNOWN.items():
        a=generate(m,tok,q,limit=64);s=a["text"].casefold()
        rows[q]=dict(answer=a,minimum_pass=bool(a["valid_utf8"] and a["nonempty"] and a["ended"] and re.search(r,s)))
    return rows
def semantic_set(dev):
    return {i for i,c in enumerate(dev["cases"]) if c["diagnostic_pass"]}
def known_set(d):
    return {q for q,rec in d.items() if rec["minimum_pass"]}
def filter_data(corpus_path,out,old,new):
    reserved={norm(q) for q in frozen_questions()}
    keep=lambda ds:[d for d in ds if not any(norm(q) in reserved for q,_ in d)]
    old=keep(old);new=keep(new)
    frozen=[audit_norm(q) for q in frozen_questions()]
    path=out/"effective-corpus.jsonl";removed=0
    with open(corpus_path,encoding="utf-8") as src,path.open("w",encoding="utf-8") as dst:
        for line in src:
            if not line.strip():continue
            d=json.loads(line)
            if d["split"]=="train" and any(q in audit_norm(d["text"]) for q in frozen):
                removed+=1;continue
            dst.write(json.dumps(d,ensure_ascii=False)+"\n")
    leaks=overlap_audit(CASES,old+new,path)
    if leaks:raise ValueError("Frozen audit overlaps actual training: "+repr(leaks))
    atomic_json(out/"train-dialogues.json",old+new)
    return old,new,path,removed

def category(q,dialog,pools):
    if len(dialog)>1:return "context"
    for cat,keys in pools.items():
        if norm(q) in keys:return cat
    return "math"
def balanced(old,new,tok):
    from .dialog_curriculum import IDENTITY,SOCIAL,FACTS,UNCERTAINTY
    lookup={"identity":{norm(q) for q,_ in IDENTITY},"social":{norm(q) for q,_ in SOCIAL},
            "facts":{norm(q) for q,_ in FACTS},"uncertainty":{norm(q) for q,_ in UNCERTAINTY}}
    b=collections.defaultdict(list)
    for d in old:
        row=encode_dialog(tok,d)
        if row:b["replay"].append((row,last_only(tok,d) if len(d)>1 else None))
    for d in new:
        row=encode_dialog(tok,d)
        if row:b[category(d[0][0],d,lookup)].append((row,last_only(tok,d) if len(d)>1 else None))
    weights={"replay":30,"context":20,"identity":10,"social":15,"facts":10,"uncertainty":5,"math":10}
    if set(weights)-set(b):raise ValueError("Missing curriculum category "+repr(set(weights)-set(b)))
    return dict(b),weights
def balanced_batch(buckets,weights,rng,batch):
    cats=rng.choices(list(weights),weights=list(weights.values()),k=batch)
    rows=[]
    for cat in cats:
        all_turns,final_turn=rng.choice(buckets[cat])
        rows.append(final_turn if final_turn and rng.random()<.5 else all_turns)
    return (*collate(rows),cats)
def per_example_loss(m,x,y):
    # Prevent a single long factual human answer from drowning out short identity or memory answers.
    losses=F.cross_entropy(m(x).transpose(1,2),y,ignore_index=PAD,reduction="none")
    valid=(y!=PAD).sum(1)
    if not valid.min()>0:raise ValueError("Padded/empty answer")
    return (losses.sum(1)/valid).mean()
def candidate_gate(base,dev,known,dnll,tnll,max_drift,max_text_drift):
    base_indices=semantic_set(base["development"]);now_indices=semantic_set(dev)
    base_known=known_set(base["known"]);now_known=known_set(known)
    checks={
        "dev_strict_gain":len(now_indices)>len(base_indices),
        "preserves_baseline_correct_dev":base_indices<=now_indices,
        "preserves_baseline_correct_known":base_known<=now_known,
        "dialog_nll_guard":math.isfinite(dnll) and dnll<=base["dialog_nll"]+max_drift,
        "text_nll_guard":math.isfinite(tnll) and tnll<=base["text_nll"]+max_text_drift,
    }
    return all(checks.values()),checks
def accepted_audit(base,candidate):
    # This gate is applied to only one dev-selected candidate. No audit-driven retry.
    fresh_base, fresh_new=base["fresh_audit"]["passed"],candidate["fresh_audit"]["passed"]
    old_base, old_new=base["audit"]["passed"],candidate["audit"]["passed"]
    checks=dict(fresh_no_regression=fresh_new>=fresh_base,old_no_regression=old_new>=old_base,
                strict_final_gain=fresh_new>fresh_base or old_new>old_base)
    return all(checks.values()),checks
def evaluation(m,tok,d_eval,t_eval,include_audit=False):
    rec=dict(weights_sha=model_hash(m),development=probe(m,tok,DEV),known=known_probes(m,tok),
             dialog_nll=score(m,d_eval),text_nll=score(m,t_eval))
    if include_audit:
        rec.update(audit=probe(m,tok,AUDIT),fresh_audit=fresh_audit(m,tok))
    return rec
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--corpus",required=True);parser.add_argument("--human-data");parser.add_argument("--previous",required=True);parser.add_argument("--out",required=True)
    parser.add_argument("--steps",type=int,default=1800);parser.add_argument("--lr",type=float,default=5e-5);parser.add_argument("--eval-every",type=int,default=150)
    parser.add_argument("--block",type=int,default=128);parser.add_argument("--batch",type=int,default=4);parser.add_argument("--threads",type=int,default=2)
    parser.add_argument("--seed",type=int,default=106);parser.add_argument("--max-dialog-drift",type=float,default=.03);parser.add_argument("--max-text-drift",type=float,default=.15)
    a=parser.parse_args()
    if not 1<=a.steps<=2400 or not 1e-6<=a.lr<=8e-5 or not 25<=a.eval_every<=300 or not 1<=a.batch<=8 or not 32<=a.block<=256:raise ValueError("Bounded conservative training")
    if not 0<=a.max_dialog_drift<=.05 or not 0<=a.max_text_drift<=.20:raise ValueError("Validation guard")
    prev=Path(a.previous).resolve();out=Path(a.out).resolve()
    if prev==out or out.exists() and any(out.iterdir()):raise ValueError("Use new empty output directory")
    out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(a.seed);torch.set_num_threads(a.threads);torch.use_deterministic_algorithms(True,warn_only=True)
    tokpath=prev/"tokenizer.json";th=sha(tokpath);tok=ByteBPE.load(tokpath)
    (out/"tokenizer.json").write_bytes(tokpath.read_bytes())
    original=prev/"lumina10-dialog-weights.pt";ck=load_previous(original,th,"dialog")
    m=Model();m.load_state_dict(ck["weights"]);baseline_hash=model_hash(m)
    if baseline_hash!=EXPECTED_DIALOG_HASH:raise ValueError("V3 must resume ORIGINAL best V1 dialogue weights exactly, not V2 base or random init")
    params=sum(p.numel() for p in m.parameters());assert params==10105920
    # Keep original checkpoint file byte-for-byte; never modify it.
    shutil.copy2(original,out/"lumina10-dialog-weights.pt")
    previous_steps=int(ck["steps"]);del ck
    from .dialog_curriculum import build_extra_dialogues
    old,held,hc=get_dialogues(a.human_data,out/"human-sources.json")
    new,manifest=build_extra_dialogues(reserved_questions=frozen_questions())
    old,new,effective,removed=filter_data(a.corpus,out,old,new)
    reserved={norm(q) for q in frozen_questions()}
    held=[d for d in held if not any(norm(q) in reserved for q,_ in d)]
    train_buckets,weights=balanced(old,new,tok)
    drows=[r for d in held if (r:=encode_dialog(tok,d))]
    if not drows:raise ValueError("No independent dialogue NLL examples")
    trdocs,vadocs=corpus(effective)
    va=[seq for d in vadocs if len(seq:=tok.encode(d)+[END])>a.block]
    if len(va)<2:raise ValueError("No independent text NLL pool")
    r=random.Random(741)
    t_eval=[text_batch(va,r,a.block,a.batch) for _ in range(24)]
    d_eval=[dialog_batch(drows,random.Random(991+i),a.batch) for i in range(24)]
    base=evaluation(m,tok,d_eval,t_eval,True)
    base["step"]=0;atomic_json(out/"baseline.json",base);print("V3_BASELINE",json.dumps(base,ensure_ascii=False),flush=True)
    data_manifest=dict(category_weights=weights,category_sizes={k:len(v) for k,v in train_buckets.items()},curriculum=manifest,
                       human_train=hc[0],human_validation=hc[1],excluded_corpus_docs=removed,
                       independent_dev_nll_rows=len(drows),development=DEV,final_audit=AUDIT,fresh_audit_cases=CASES,
                       exact_overlap_audit=[],train_dialogues_sha256=sha(out/"train-dialogues.json"))
    atomic_json(out/"curriculum-manifest.json",data_manifest)
    # Optimizer state from V1 best SFT was not retained in the public artifact. NEW optimizer;
    # every parameter still begins from the actual original best trained dialogue checkpoint.
    optimizer=torch.optim.AdamW(m.parameters(),lr=a.lr)
    rng=random.Random(a.seed+7);tokens=0;counts=collections.Counter();intermediate=[];best_key=None;best_step=0
    md=dict(phase="dialog",tokenizer_sha256=th,corpus_sha256=sha(effective),
            source_dialog_weights_sha=baseline_hash,previous_dialog_steps=previous_steps,training_mode="conservative_v3_from_v1_dialog")
    t=time.monotonic();m.train()
    for i in range(a.steps):
        x,y,cats=balanced_batch(train_buckets,weights,rng,a.batch);counts.update(cats)
        optimizer.zero_grad(set_to_none=True);objective=per_example_loss(m,x,y);objective.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);optimizer.step();tokens+=int((y!=PAD).sum())
        if (i+1)%100==0 or i+1==a.steps:
            print("V3 SFT",i+1,"nll",round(float(objective.detach()),4),"tokens",tokens,"elapsed",round(time.monotonic()-t,1),flush=True)
        if (i+1)%a.eval_every==0 or i+1==a.steps:
            rec=evaluation(m,tok,d_eval,t_eval,False)
            eligible,checks=candidate_gate(base,rec["development"],rec["known"],rec["dialog_nll"],rec["text_nll"],a.max_dialog_drift,a.max_text_drift)
            rec.update(step=i+1,eligible=eligible,checks=checks,tokens=tokens)
            intermediate.append(rec);atomic_json(out/"intermediate.json",intermediate)
            print("V3_INTERMEDIATE",json.dumps(rec,ensure_ascii=False),flush=True)
            key=(rec["development"]["passed"],len(known_set(rec["known"])),-rec["dialog_nll"],-rec["text_nll"])
            if eligible and (best_key is None or key>best_key):
                best_key=key;best_step=i+1
                checkpoint(out/"candidate-dialog.pt",m,optimizer,dict(md,steps=previous_steps+best_step,tokens=tokens))
            m.train()
    candidate=None;decision="baseline retained: no eligible development improvement";final_checks=None
    if best_step:
        candidate_ck=load_previous(out/"candidate-dialog.pt",th,"dialog");m.load_state_dict(candidate_ck["weights"]);m.eval()
        # Final audit only ONCE for the sole dev-selected candidate; no retry on audit.
        candidate=evaluation(m,tok,d_eval,t_eval,True)
        candidate["step"]=best_step
        accepted,final_checks=accepted_audit(base,candidate)
        if accepted:
            selected={k:v for k,v in candidate_ck.items() if k!="optimizer"}
            temp=out/"selected-dialog.tmp"
            torch.save(selected,temp);temp.replace(out/"lumina10-dialog-weights.pt")
            decision="candidate accepted: development and final audit improvement"
        else:decision="baseline retained: candidate failed frozen final audit gate"
    selected_ck=load_previous(out/"lumina10-dialog-weights.pt",th,"dialog")
    selected_model=Model().eval();selected_model.load_state_dict(selected_ck["weights"])
    with torch.no_grad():
        x=torch.tensor([[USER,65,66,BOT]])
        torch.testing.assert_close(selected_model(x),selected_model(F.pad(x,(0,1),value=42))[:,:-1],atol=1e-4,rtol=1e-4)
    selected_hash=model_hash(selected_model)
    selected=base if selected_hash==baseline_hash else candidate
    if selected["weights_sha"]!=selected_hash:raise RuntimeError("Selected weights/report mismatch")
    if selected_hash==baseline_hash and sha(out/"lumina10-dialog-weights.pt")!=sha(original):raise RuntimeError("Rollback failed to preserve original file")
    report=dict(model="Own Lumina 10M V3 conservative dialogue fine-tune",parameters=params,config=CONFIG,
                origin="original best V1 dialogue weights",source_dialog_weights_sha=baseline_hash,tokenizer_sha256=th,
                source_dialog_file_sha=sha(original),selected_weights_sha=selected_hash,selected_dialog_file_sha=sha(out/"lumina10-dialog-weights.pt"),
                previous_dialog_steps=previous_steps,train_steps=a.steps,learning_rate=a.lr,processed_answer_tokens=tokens,
                sampling_counts=dict(counts),selected_candidate_step=best_step,decision=decision,
                final_audit_gate=final_checks,baseline=base,candidate=candidate,selected=selected,
                curriculum=data_manifest,corpus_sha256=sha(effective),input_corpus_sha256=sha(a.corpus),
                checks="source hash, tokenizer identity, finite update, selected file hash, causal test; baseline kept byte-for-byte if rejected",
                readiness="Diagnostic minimums only, not a general quality guarantee. No runtime fallback text.")
    atomic_json(out/"report.json",report)
    print("V3_FINAL_REPORT",json.dumps(report,ensure_ascii=False),flush=True)
if __name__=="__main__":main()
