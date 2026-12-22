"""V8 counterfactual context training, fixed own V6 anchor. No inference-time rules."""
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
from .v6_train import FlexibleSpans,answer_loss,fresh as evaluate,full_eval,devset
from .v6_data import DEV as DEV6,VAL as VAL6
from .v7_train import V6_FILE,V6_HASH,V1_FILE,BASE_FILE
from .v8_data import TRAIN,DEV_PAIR,AUDIT_PAIR,DEV,AUDIT,VAL,pair_rows,reserves,conversations
from .heldout import normalized
def per_nll(logits,y):
    l=F.cross_entropy(logits.transpose(1,2),y,ignore_index=PAD,reduction="none")
    return l.sum(1)/(y!=PAD).sum(1).clamp(min=1)
def pair_batch(tok,pairs):
    rows=[]
    for a,b in pairs:
        rows.extend([last_only(tok,a),last_only(tok,a,b[-1][1]),last_only(tok,b),last_only(tok,b,a[-1][1])])
    if any(x is None for x in rows):raise ValueError("Too long counterfactual pair")
    return collate(rows)
def pair_loss(m,x,y):
    v=per_nll(m(x),y).view(-1,4)
    pos=v[:,[0,2]];neg=v[:,[1,3]]
    # Both directions: a different fact must reverse the answer ranking.
    return pos.mean()+.35*F.relu(.40+pos-neg).mean(),(neg-pos).mean()
@torch.no_grad()
def pair_eval(m,tok,pairs):
    m.eval();rows=[]
    for a,b in pairs:
        x,y=pair_batch(tok,[(a,b)]);v=per_nll(m(x),y).tolist()
        gap1=v[1]-v[0];gap2=v[3]-v[2]
        rows.append(dict(context_a=a[:-1],context_b=b[:-1],question=a[-1][0],answer_a=a[-1][1],answer_b=b[-1][1],gap_a=gap1,gap_b=gap2,
                         correct_rankings=int(gap1>0)+int(gap2>0),both=gap1>0 and gap2>0))
    return dict(correct_rankings=sum(r["correct_rankings"] for r in rows),total_rankings=2*len(rows),
                both=sum(r["both"] for r in rows),pairs=len(rows),mean_gap=sum(r["gap_a"]+r["gap_b"] for r in rows)/(2*len(rows)),rows=rows)
def anchor_loss(m,anchor,x,y):
    logits=m(x);ce=per_nll(logits,y).mean()
    with torch.no_grad():target=F.softmax(anchor(x)/2,dim=-1)
    kl=F.kl_div(F.log_softmax(logits/2,dim=-1),target,reduction="none").sum(-1)*4
    valid=(y!=PAD);return .65*ce+.35*(kl*valid).sum()/valid.sum().clamp(min=1)
def main():
    p=argparse.ArgumentParser();p.add_argument("--previous",required=True);p.add_argument("--out",required=True)
    p.add_argument("--min-seconds",type=float,default=1200);p.add_argument("--max-seconds",type=float,default=1500)
    p.add_argument("--max-steps",type=int,default=18000);p.add_argument("--eval-every",type=int,default=600)
    p.add_argument("--batch",type=int,default=4);p.add_argument("--threads",type=int,default=2);p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    if not a.smoke and (a.min_seconds<1200 or a.max_seconds>1650 or not 200<=a.eval_every<=1000):raise ValueError("Production duration/validation bounds")
    if a.max_seconds<a.min_seconds or a.max_steps>20000 or a.batch!=4:raise ValueError("Invalid bounds/paired batch")
    torch.manual_seed(188);torch.set_num_threads(a.threads);torch.use_deterministic_algorithms(True,warn_only=True)
    prev=Path(a.previous).resolve();out=Path(a.out).resolve()
    if prev==out or out.exists() and any(out.iterdir()):raise ValueError("Use separate output directory")
    out.mkdir(parents=True,exist_ok=True)
    for name,digest in [("candidate-dialog.pt",V6_FILE),("lumina10-dialog-weights.pt",V1_FILE),("lumina10-base.pt",BASE_FILE)]:
        if sha(prev/name)!=digest:raise ValueError("Unequal source "+name)
    th=sha(prev/"tokenizer.json");tok=ByteBPE.load(prev/"tokenizer.json");enc=FastEncoder(tok)
    for f in ["tokenizer.json","lumina10-base.pt"]:shutil.copy2(prev/f,out/f)
    shutil.copy2(prev/"candidate-dialog.pt",out/"lumina10-dialog-weights.pt")
    shutil.copy2(prev/"lumina10-dialog-weights.pt",out/"v1-rollback.pt")
    m=Model();anchor=Model();assert sum(z.numel() for z in m.parameters())==10105920
    blocked={normalized(q) for q in reserves()};oldbins=json.loads((prev/"train-dialogues.json").read_text(encoding="utf-8"))
    bins={k:[d for d in ds if not any(normalized(q) in blocked for q,_ in d)] for k,ds in oldbins.items()}
    bins["new_followup"]=[d for d in conversations() if not any(normalized(q) in blocked for q,_ in d)]
    pairs=pair_rows(TRAIN,188,42);pairs=[(x,y) for x,y in pairs if not any(normalized(q) in blocked for d in [x,y] for q,_ in d)]
    dev_pairs=pair_rows(DEV_PAIR,189,1);audit_pairs=pair_rows(AUDIT_PAIR,190,1)
    assert len(pairs)>=400 and len(bins["new_followup"])>=12
    atomic_json(out/"train-dialogues.json",bins);atomic_json(out/"train-counterfactuals.json",pairs)
    trainrows={k:[(z,last_only(tok,d) if len(d)>1 else None) for d in ds if (z:=encode_dialog(tok,d))] for k,ds in bins.items()}
    freshq={normalized(s) for _,q,prior,_ in DEV+AUDIT for s in (q,prior) if s}
    freshq.update(normalized(q) for p,q,a,vs in DEV_PAIR+AUDIT_PAIR)
    freshq.update(normalized(p.format(v)) for p,q,a,vs in DEV_PAIR+AUDIT_PAIR for v in vs)
    prior_q={normalized(q) for ds in oldbins.values() for d in ds for q,_ in d}
    if freshq&prior_q:raise ValueError("New evaluation overlaps prior dialogue: "+repr(freshq&prior_q))
    text=collections.defaultdict(list)
    with (prev/"effective-corpus.jsonl").open(encoding="utf-8") as f, (out/"effective-corpus.jsonl").open("w",encoding="utf-8") as dst:
        for line in f:
            d=json.loads(line)
            if d["split"]=="train" and any(q in normalized(d["text"]) for q in freshq):raise ValueError("New probe in previous text")
            text[(d["v6_source_group"],d["split"])].append(d["text"]);dst.write(line)
    pools={k:FlexibleSpans(v,enc) for k,v in text.items()}
    oe=[pools[("old","validation")].batch(random.Random(740+i),a.batch,128) for i in range(24)]
    ne=[pools[("fresh","validation")].batch(random.Random(741+i),a.batch,128) for i in range(24)]
    drows=[x for d in VAL6+VAL if (x:=encode_dialog(tok,d))]
    de=[dialog_batch(drows,random.Random(861+i),a.batch) for i in range(24)]
    def dev():
        return dict(weights_sha=model_hash(m),fresh_dev=evaluate(m,tok,DEV),v6_dev=evaluate(m,tok,DEV6),known=known_probes(m,tok),
                    pair_dev=pair_eval(m,tok,dev_pairs),dialog_nll=score(m,de),old_text_nll=score(m,oe),fresh_text_nll=score(m,ne))
    def audit():
        return dict(**dev(),fresh_audit=evaluate(m,tok,AUDIT),pair_audit=pair_eval(m,tok,audit_pairs),prior=full_eval(m,tok,de,oe,ne))
    v1=load_previous(prev/"lumina10-dialog-weights.pt",th,"dialog");m.load_state_dict(v1["weights"]);assert model_hash(m)==EXPECTED_DIALOG_HASH;del v1
    base1=audit()
    v6=load_previous(prev/"candidate-dialog.pt",th,"dialog");m.load_state_dict(v6["weights"]);anchor.load_state_dict(v6["weights"]);assert model_hash(m)==V6_HASH and v6["steps"]==450;del v6
    anchor.eval();anchor.requires_grad_(False)
    base6=audit();atomic_json(out/"baseline-v1.json",base1);atomic_json(out/"baseline-v6.json",base6)
    print("V8_BASELINES",json.dumps(dict(v1=base1,v6=base6),ensure_ascii=False),flush=True)
    weights={"address":22,"social":20,"identity":10,"context":10,"facts":10,"human":8,"uncertainty":5,"math":2,"new_followup":13}
    opt=torch.optim.AdamW(m.parameters(),lr=2.0e-5);r=random.Random(188);active=0;step=0;counts=collections.Counter();best=None;rank=None;curve=[]
    def meta():
        return dict(phase="dialog",steps=450+step,tokens=sum(counts.values()),tokenizer_sha256=th,source_v6_dialog_sha=V6_HASH,actual_optimizer_seconds=active)
    def dialog_rows(k):
        rr=[]
        for _ in range(a.batch):
            row,last=r.choice(trainrows[k]);rr.append(last if last and r.random()<.75 else row)
        return collate(rr)
    while active<a.max_seconds and step<a.max_steps and active<a.min_seconds:
        m.train();t=time.monotonic();opt.zero_grad(set_to_none=True)
        for g in opt.param_groups:g["lr"]=2.0e-5*(.5+.5*max(0.,1-active/max(1,a.min_seconds)))
        cycle=step%10
        if cycle==0:
            x,y=pools[(r.choice(["old","fresh"]),"train")].batch(r,a.batch,128);l=loss(m,x,y);cat="language_replay"
        elif cycle in (1,4,7,9):
            x,y=pair_batch(tok,[r.choice(pairs)]);l,gap=pair_loss(m,x,y);cat="paired_counterfactual"
        else:
            k=r.choices(list(weights),weights=list(weights.values()),k=1)[0];x,y=dialog_rows(k)
            if cycle in (2,5,8) and k!="new_followup":l=anchor_loss(m,anchor,x,y);cat="anchored_"+k
            else:l=answer_loss(m,x,y);cat=k
        l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
        active+=time.monotonic()-t;step+=1;counts[cat]+=int((y!=PAD).sum())
        if step%100==0:print("V8 OPTIMIZER",step,"seconds",round(active,2),"loss",round(float(l.detach()),4),flush=True)
        if step%a.eval_every==0 or active>=a.min_seconds or step>=a.max_steps:
            now=dev();pd=now["pair_dev"];bpd=base6["pair_dev"]
            checks=dict(pair_gain=pd["both"]>bpd["both"] and pd["correct_rankings"]>bpd["correct_rankings"],
              fresh_no_regress=now["fresh_dev"]["passed"]>=base6["fresh_dev"]["passed"],
              preserve_v6=devset(base6["v6_dev"])<=devset(now["v6_dev"]),
              preserve_known=known_set(base6["known"])<=known_set(now["known"]),
              dialog=now["dialog_nll"]<=base6["dialog_nll"]+.12,
              text_old=now["old_text_nll"]<=base6["old_text_nll"]+.20,
              text_fresh=now["fresh_text_nll"]<=base6["fresh_text_nll"]+.20)
            now.update(step=step,actual_optimizer_seconds=active,eligible=all(checks.values()),checks=checks);curve.append(now)
            atomic_json(out/"intermediate.json",curve);print("V8_DEV",json.dumps(now,ensure_ascii=False),flush=True)
            checkpoint(out/"last-dialog.pt",m,opt,meta())
            key=(pd["both"],now["fresh_dev"]["passed"],pd["correct_rankings"],-now["dialog_nll"])
            if now["eligible"] and (rank is None or key>rank):
                rank=key;best=step;checkpoint(out/"candidate-dialog.pt",m,opt,meta())
    candidate=None;checks=None;decision="V6 retained: no eligible development checkpoint"
    if best:
        ck=load_previous(out/"candidate-dialog.pt",th,"dialog");m.load_state_dict(ck["weights"]);candidate=audit()
        def suites(rec):
            p=rec["prior"];v5=p["prior_safety"];v4=v5["prior_safety"];old=v4["old_safety"]
            return dict(v6=p["fresh_audit"]["passed"],v5=v5["fresh_audit"]["passed"],v4=v4["fresh_audit"]["passed"],frozen=old["frozen"]["passed"],original=old["original"]["passed"])
        s1,s6,sn=map(suites,[base1,base6,candidate]);checks={k:sn[k]>=s6[k] for k in sn}
        checks["old_v1_frozen_floor"]=sn["frozen"]>=s1["frozen"]
        checks["fresh_strict_gain"]=candidate["fresh_audit"]["passed"]>base6["fresh_audit"]["passed"]
        checks["pair_generalization"]=candidate["pair_audit"]["both"]>base6["pair_audit"]["both"] and candidate["pair_audit"]["correct_rankings"]>base6["pair_audit"]["correct_rankings"]
        checks["preserve_v6_audit_examples"]=devset(base6["prior"]["fresh_audit"])<=devset(candidate["prior"]["fresh_audit"])
        checks["actual_20m"]=active>=1200
        decision="V6 retained: final audit gate rejected candidate"
        if all(checks.values()) and not a.smoke:
            torch.save({k:v for k,v in ck.items() if k!="optimizer"},out/"lumina10-dialog-weights.pt")
            decision="V8 accepted for review; no automatic deployment"
    report=dict(model="Own Lumina V8 counterfactual context",parameters=10105920,source_v6=V6_HASH,actual_optimizer_seconds=active,actual_optimizer_minutes=active/60,
        added_steps=step,token_counts=dict(counts),bins={k:len(v) for k,v in bins.items()},train_pairs=len(pairs),selected_dev_step=best,
        baseline_v1=base1,baseline_v6=base6,candidate=candidate,final_gate=checks,decision=decision,
        serving_file_sha=sha(out/"lumina10-dialog-weights.pt"),smoke=a.smoke)
    atomic_json(out/"report.json",report);print("V8_FINAL_REPORT",json.dumps(report,ensure_ascii=False),flush=True)
if __name__=="__main__":main()
