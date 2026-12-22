"""V6 language-first continuation. Minimum wall time measures actual optimizer steps only."""
import argparse,array,bisect,collections,hashlib,json,math,random,re,shutil,time
from pathlib import Path
import torch
from torch.nn import functional as F
from .model import Model,CONFIG
from .tokenizer import ByteBPE,PAD,USER,BOT,END
from .train import sha,model_hash,encode_dialog,dialog_batch,score,checkpoint,generate,loss
from .continue_training import atomic_json,last_only,collate,load_previous
from .v3_finetune import EXPECTED_DIALOG_HASH,known_probes,known_set
from .v4_train import FastEncoder,SpanPool,evaluate_audits as old_audits
from .v5_train import evaluate_final as v5_audits
from .v6_data import prepare,reserved,DEV,AUDIT,VAL
from .heldout import normalized

V4_BASE_SHA="b4abf4f6044dbb38d460e95c460586953b28142cb7d6844a66f4047e0fb20d77"
V4_WEIGHT_SHA="21f661ec3ef51eee47e352abfc6c479070ab4357e094c08c208b7e78e1bdb116"
class FlexibleSpans:
    """Document-local windows weighted by count of valid offsets; reusable at multiple lengths."""
    def __init__(self,docs,enc,lengths=(64,128,256)):
        self.data=[];self.tokens=0
        for txt in docs:
            seq=array.array("H",enc.encode(txt)+[END])
            if len(seq)>min(lengths):
                self.data.append(seq);self.tokens+=len(seq)
        self.index={}
        for size in lengths:
            rows=[];ends=[];n=0
            for seq in self.data:
                if len(seq)<=size:continue
                rows.append(seq);n+=len(seq)-size;ends.append(n)
            if not n:continue
            self.index[size]=(rows,ends,n)
    def batch(self,rng,n,size):
        rows,ends,valid=self.index[size];out=[]
        for _ in range(n):
            pos=rng.randrange(valid);idx=bisect.bisect_right(ends,pos)
            start=pos-(ends[idx-1] if idx else 0);out.append(list(rows[idx][start:start+size+1]))
        t=torch.tensor(out,dtype=torch.long);return t[:,:-1],t[:,1:]
def clean_corpus(old,fresh,out,reserve):
    blocked=[normalized(q) for q in reserve]
    records=[];seen_ids=set();counters=collections.Counter()
    for source,path in [("old",old),("fresh",fresh)]:
        with open(path,encoding="utf-8") as f:
            for line in f:
                if not line.strip():continue
                d=json.loads(line);counters[source+"_read"]+=1
                if d.get("split") not in ("train","validation") or not d.get("id") or not d.get("license"):raise ValueError("Missing source provenance")
                if d["id"] in seen_ids:counters["duplicate_id"]+=1;continue
                text=d.get("text","")
                clean=re.sub(r"</?TAG>|\(\s*\)","",text)
                clean=re.sub(r"[ \t]+"," ",clean).strip()
                letters=re.findall(r"[A-Za-zА-Яа-яЁё]",clean);ru=len(re.findall(r"[А-Яа-яЁё]",clean))
                if len(clean)<90 or not letters or ru/len(letters)<.60 or re.search(r"https?://|\b[^\s]+@[^\s]+\.[^\s]+\b|<TAG>|\ufffd",clean):
                    counters["poor_text"]+=1;continue
                if len(re.findall(r"\d",clean))>len(clean)*.12:counters["digit_heavy"]+=1;continue
                normed=normalized(clean)
                if d["split"]=="train" and any(q in normed for q in blocked):counters["frozen_prompt"]+=1;continue
                digest=hashlib.sha256(normed.encode()).hexdigest()
                d=dict(d);d["v6_source_group"]=source;d["source_text_sha256"]=hashlib.sha256(text.encode()).hexdigest()
                d["text"]=clean;d["sha256"]=hashlib.sha256(clean.encode()).hexdigest();d["v6_transform"]="Removed conversion TAG/empty parentheses, normalized spaces, filtered low-Russian or digit-heavy documents"
                records.append((digest,d));seen_ids.add(d["id"])
    val_hashes={h for h,d in records if d["split"]=="validation"}
    seen=set();groups=collections.defaultdict(list)
    with out.open("w",encoding="utf-8") as f:
        for h,d in records:
            if h in seen or d["split"]=="train" and h in val_hashes:counters["duplicate_text"]+=1;continue
            seen.add(h);groups[(d["v6_source_group"],d["split"])].append(d)
            f.write(json.dumps(d,ensure_ascii=False)+"\n")
    for x in ("old","fresh"):
        for split in ("train","validation"):counters[x+"_"+split]=len(groups[(x,split)])
    return groups,dict(counters)
def role_lm_row(tok,pairs):
    ids=[];w=[]
    for q,a in pairs:
        u=[USER,*tok.encode(q.strip()),BOT];r=[*tok.encode(a.strip()),END]
        # Include explicit role tokens and learn prompt language, but prioritize response.
        ids.extend(u+r);w.extend([.5]*len(u)+[1.]*len(r))
    if not 2<=len(ids)<=CONFIG["context"]+1:return None
    return ids[:-1],ids[1:],w[1:]
def role_batch(rows,rng,b):
    chosen=[rng.choice(rows) for _ in range(b)]
    x,y=collate([(r[0],r[1]) for r in chosen])
    w=torch.nn.utils.rnn.pad_sequence([torch.tensor(r[2],dtype=torch.float32) for r in chosen],batch_first=True,padding_value=0)
    return x,y,w
def role_loss(m,x,y,w):
    l=F.cross_entropy(m(x).transpose(1,2),y,ignore_index=PAD,reduction="none")
    return ((l*w).sum(1)/w.sum(1).clamp(min=1)).mean()
def answer_loss(m,x,y):
    l=F.cross_entropy(m(x).transpose(1,2),y,ignore_index=PAD,reduction="none")
    return (l.sum(1)/(y!=PAD).sum(1).clamp(min=1)).mean()
@torch.no_grad()
def plain_sample(m,tok,prompt,limit=96):
    m.eval();seq=tok.encode(prompt);out=[]
    for _ in range(min(limit,CONFIG["context"]-len(seq))):
        logits=m(torch.tensor([seq],dtype=torch.long))[0,-1].clone()
        logits[PAD:END]=float("-inf");logits[tok.size:]=float("-inf")
        k=int(logits.argmax())
        if k==END:break
        out.append(k);seq.append(k)
    try:s=tok.decode(out);valid=True
    except UnicodeDecodeError:s=tok.decode(out,errors="replace");valid=False
    return dict(prompt=prompt,generation=s,valid_utf8=valid)
def text_probes(m,tok,docs):
    # Short, attributed unseen validation prefixes; never train on these docs.
    out=[]
    for d in sorted(docs,key=lambda d:hashlib.sha256(d["id"].encode()).hexdigest())[:3]:
        prefix=d["text"][:160].rsplit(" ",1)[0].strip()
        rec=plain_sample(m,tok,prefix,64);rec.update(source=d.get("revision_url",d.get("url")),id=d["id"],license=d["license"])
        out.append(rec)
    return out
def fresh(m,tok,cases):
    out=[]
    for typ,q,prior,pat in cases:
        history=[];first=None
        if prior:
            first=generate(m,tok,prior,limit=48);history=[(prior,first["text"])]
        a=generate(m,tok,q,prior=history,limit=64);s=a["text"].casefold()
        integrity=a["valid_utf8"] and a["nonempty"] and a["ended"] and "\ufffd" not in s
        words=re.findall(r"\w+",s);repeat=any(words[i]==words[i+1]==words[i+2]==words[i+3] for i in range(len(words)-3))
        semantic=bool(re.search(pat,s))
        if "lumina" in pat:semantic &= not bool(re.search(r"chatgpt|qwen|claude|openai|gpt",s))
        out.append(dict(kind=typ,prompt=q,prior_question=prior,first_answer=first,required=pat,generation=a,
                        integrity=bool(integrity),repetition=repeat,passed=bool(integrity and semantic and not repeat)))
    return dict(passed=sum(r["passed"] for r in out),total=len(out),rows=out)
def devset(p):return {i for i,r in enumerate(p["rows"]) if r["passed"]}
def eval_dev(m,tok,d_eval,old_eval,new_eval):
    return dict(weights_sha=model_hash(m),fresh_dev=fresh(m,tok,DEV),known=known_probes(m,tok),dialog_nll=score(m,d_eval),
                old_text_nll=score(m,old_eval),fresh_text_nll=score(m,new_eval))
def full_eval(m,tok,d_eval,oe,ne):
    r=eval_dev(m,tok,d_eval,oe,ne);r.update(fresh_audit=fresh(m,tok,AUDIT),prior_safety=v5_audits(m,tok));return r
def dev_gate(b,c):
    checks=dict(strict_dev_gain=c["fresh_dev"]["passed"]>b["fresh_dev"]["passed"],
                preserve_v1_dev=devset(b["fresh_dev"])<=devset(c["fresh_dev"]),
                preserve_known=known_set(b["known"])<=known_set(c["known"]),
                dialog_nll_guard=math.isfinite(c["dialog_nll"]) and c["dialog_nll"]<=b["dialog_nll"]+.10,
                old_text_guard=c["old_text_nll"]<=b["old_text_nll"]+.25,
                fresh_text_guard=c["fresh_text_nll"]<=b["fresh_text_nll"]+.25)
    return all(checks.values()),checks
def final_gate(b,c):
    oldb,oldc=b["prior_safety"],c["prior_safety"]
    checks=dict(fresh_strict_gain=c["fresh_audit"]["passed"]>b["fresh_audit"]["passed"],
                v5_no_regress=oldc["fresh_audit"]["passed"]>=oldb["fresh_audit"]["passed"],
                v4_no_regress=oldc["prior_safety"]["fresh_audit"]["passed"]>=oldb["prior_safety"]["fresh_audit"]["passed"],
                frozen_no_regress=oldc["prior_safety"]["old_safety"]["frozen"]["passed"]>=oldb["prior_safety"]["old_safety"]["frozen"]["passed"],
                original_no_regress=oldc["prior_safety"]["old_safety"]["original"]["passed"]>=oldb["prior_safety"]["old_safety"]["original"]["passed"])
    return all(checks.values()),checks
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--previous-v4",required=True);p.add_argument("--previous-v5",required=True);p.add_argument("--fresh-corpus",required=True);p.add_argument("--out",required=True)
    p.add_argument("--min-train-seconds",type=float,default=1200);p.add_argument("--min-steps",type=int,default=6500)
    p.add_argument("--max-train-seconds",type=float,default=1650);p.add_argument("--max-steps",type=int,default=12000)
    p.add_argument("--sft-steps",type=int,default=700);p.add_argument("--eval-every",type=int,default=500)
    p.add_argument("--batch",type=int,default=4);p.add_argument("--threads",type=int,default=2);p.add_argument("--resume");p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    if not a.smoke and (a.min_train_seconds<1200 or a.min_steps<5000 or a.max_steps>12000 or a.max_train_seconds>1800):
        raise ValueError("Production V6 requires at least 1200 elapsed optimizer seconds and bounded steps/time")
    if a.max_train_seconds<a.min_train_seconds or a.max_steps<a.min_steps or not 1<=a.sft_steps<=900 or not 1<=a.batch<=6:raise ValueError("Invalid training bounds")
    if not a.smoke and not 100<=a.eval_every<=1000:raise ValueError("Evaluation interval")
    prev=Path(a.previous_v4).resolve();v5=Path(a.previous_v5).resolve();out=Path(a.out).resolve()
    if out in (prev,v5) or out.exists() and any(out.iterdir()):raise ValueError("Use separate empty output directory")
    out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(166);torch.set_num_threads(a.threads);torch.use_deterministic_algorithms(True,warn_only=True)
    tokpath=prev/"tokenizer.json";th=sha(tokpath);tok=ByteBPE.load(tokpath);enc=FastEncoder(tok)
    (out/"tokenizer.json").write_bytes(tokpath.read_bytes())
    original=prev/"lumina10-dialog-weights.pt";basepath=prev/"lumina10-base.pt"
    base=load_previous(basepath,th,"pretrain")
    if sha(basepath)!=V4_BASE_SHA or int(base["steps"])!=9300 or int(base["tokens"])!=4650639:raise ValueError("Need exact own V4 base")
    m=Model();m.load_state_dict(base["weights"]);v4hash=model_hash(m)
    if v4hash!=V4_WEIGHT_SHA:raise ValueError("V4 weight digest mismatch")
    v1=load_previous(original,th,"dialog");m.load_state_dict(v1["weights"]);v1hash=model_hash(m)
    if v1hash!=EXPECTED_DIALOG_HASH:raise ValueError("Need original serving V1")
    del v1;shutil.copy2(original,out/"lumina10-dialog-weights.pt")
    if sum(z.numel() for z in m.parameters())!=10105920:raise ValueError("Architecture changed")
    groups,clean_counts=clean_corpus(prev/"corpus.jsonl",Path(a.fresh_corpus),out/"effective-corpus.jsonl",reserved())
    if not a.smoke and (clean_counts["fresh_train"]<300 or clean_counts["fresh_validation"]<20):
        raise ValueError("Insufficient independent fresh public corpus; no silent old-data-only training")
    pools={k:FlexibleSpans([d["text"] for d in ds],enc) for k,ds in groups.items()}
    for key in [("old","train"),("old","validation"),("fresh","train"),("fresh","validation")]:
        if key not in pools or 128 not in pools[key].index:raise ValueError("Missing independent corpus split "+repr(key))
    print("V6 CORPUS",clean_counts,{str(k):p.tokens for k,p in pools.items()},"BPE cache",enc.piece.cache_info(),flush=True)
    bins,manifest=prepare(prev);all_train=[d for ds in bins.values() for d in ds];atomic_json(out/"train-dialogues.json",bins);atomic_json(out/"data-manifest.json",manifest)
    # New exact heldout prompts absent from prior V4/V5 dialogue and new LM corpus.
    hold={normalized(s) for _,q,prior,_ in DEV+AUDIT for s in (q,prior) if s}
    oldq={normalized(q) for d in json.loads((prev/"train-dialogues.json").read_text(encoding="utf-8")) for q,_ in d}
    v5_bins=json.loads((v5/"train-dialogues.json").read_text(encoding="utf-8"))
    oldq.update(normalized(q) for ds in v5_bins.values() for d in ds for q,_ in d)
    oldq.update(normalized(q) for d in all_train for q,_ in d)
    overlap=sorted(hold & oldq)
    # Also inspect exact text occurrence in original V4 corpus, even if filtered from V6.
    hits=set()
    with open(prev/"effective-corpus.jsonl",encoding="utf-8") as f:
        for line in f:
            if not line.strip():continue
            d=json.loads(line)
            if d["split"]=="train":
                t=normalized(d["text"]);hits.update(q for q in hold if q in t)
    overlap+=sorted(hits)
    if overlap:raise ValueError("Fresh probe occurs verbatim in previous/current train: "+repr(overlap))
    r=random.Random(741);old_eval=[pools[("old","validation")].batch(r,a.batch,128) for _ in range(32)]
    r=random.Random(742);new_eval=[pools[("fresh","validation")].batch(r,a.batch,128) for _ in range(32)]
    drows=[x for d in VAL if (x:=encode_dialog(tok,d))];d_eval=[dialog_batch(drows,random.Random(861+i),a.batch) for i in range(32)]
    baseline=full_eval(m,tok,d_eval,old_eval,new_eval);atomic_json(out/"baseline.json",baseline);print("V6_BASELINE",json.dumps(baseline,ensure_ascii=False),flush=True)
    v5ck=load_previous(v5/"candidate-dialog.pt",th,"dialog")
    m.load_state_dict(v5ck["weights"]);v5hash=model_hash(m);del v5ck
    v5_comparator=eval_dev(m,tok,d_eval,old_eval,new_eval);v5_comparator["fresh_audit"]=fresh(m,tok,AUDIT)
    atomic_json(out/"v5-rejected-comparator.json",v5_comparator);print("V6_V5_REJECTED_COMPARATOR",json.dumps(v5_comparator,ensure_ascii=False),flush=True)
    m.load_state_dict(base["weights"]);opt=torch.optim.AdamW(m.parameters(),lr=1.6e-4);opt.load_state_dict(base["optimizer"])
    for g in opt.param_groups:g["lr"]=1.6e-4
    old_steps=int(base["steps"]);old_tokens=int(base["tokens"]);del base
    before_old=score(m,old_eval);before_new=score(m,new_eval);start_text=text_probes(m,tok,groups[("fresh","validation")])
    atomic_json(out/"base-before.json",dict(old_text_nll=before_old,fresh_text_nll=before_new,raw_text=start_text))
    effective_sha=sha(out/"effective-corpus.jsonl")
    active=0.;steps=0;tokens=0;role_tokens=0;raw_tokens=0;curve=[];best_key=None;best_step=0
    if a.resume:
        resume=load_previous(Path(a.resume),th,"pretrain")
        if resume.get("source_v4_base_sha")!=v4hash or resume.get("corpus_sha256")!=effective_sha:raise ValueError("Resume not same V6 lineage/corpus")
        m.load_state_dict(resume["weights"]);opt.load_state_dict(resume["optimizer"])
        steps=int(resume["steps"])-old_steps;tokens=int(resume["tokens"])-old_tokens;active=float(resume["actual_optimizer_seconds"])
        raw_tokens=int(resume.get("raw_tokens",tokens));role_tokens=int(resume.get("role_tokens",0));del resume
    rl={k:[x for d in ds if (x:=role_lm_row(tok,d))] for k,ds in bins.items()}
    rw={"address":35,"context":25,"human":15,"social":10,"facts":5,"identity":5,"uncertainty":4,"math":1}
    if any(not rl.get(k) for k in rw):raise ValueError("Missing role-LM category")
    rng=random.Random(166+steps);rng2=random.Random(167+steps)
    last_saved_step=-1;m.train()
    def metadata():
        return dict(phase="pretrain",steps=old_steps+steps,tokens=old_tokens+tokens,tokenizer_sha256=th,corpus_sha256=effective_sha,
                    source_v4_base_sha=v4hash,actual_optimizer_seconds=active,raw_tokens=raw_tokens,role_tokens=role_tokens,training_mode="V6 language-first")
    # Timer starts/stops around each real optimizer update only; evaluation, setup,
    # checkpoints, tokenization and network are completely outside this sum.
    while steps<a.max_steps and active<a.max_train_seconds and (steps<a.min_steps or active<a.min_train_seconds):
        begin=time.monotonic();opt.zero_grad(set_to_none=True)
        if steps%10==9:
            k=rng2.choices(list(rw),weights=list(rw.values()),k=1)[0]
            x,y,w=role_batch(rl[k],rng2,a.batch);obj=role_loss(m,x,y,w);n=int((w>0).sum());role_tokens+=n
        else:
            group="fresh" if rng.random()<.65 else "old";length=rng.choices([64,128,256],weights=[5,75,20],k=1)[0]
            p=pools[(group,"train")];length=length if length in p.index else 128
            x,y=p.batch(rng,a.batch,length);obj=loss(m,x,y);n=int((y!=PAD).sum());raw_tokens+=n
        obj.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
        # Synchronization implicit on CPU; record actual update elapsed including batch+forward/backward+optimizer only.
        active+=time.monotonic()-begin;steps+=1;tokens+=n
        if steps%100==0:print("V6 LM STEP",steps,"loss",round(float(obj.detach()),4),"actual_optimizer_seconds",round(active,2),"tokens",tokens,flush=True)
        if steps%a.eval_every==0 or steps>=a.max_steps or active>=a.max_train_seconds or (steps>=a.min_steps and active>=a.min_train_seconds):
            oldn=score(m,old_eval);newn=score(m,new_eval)
            ok=math.isfinite(oldn) and math.isfinite(newn) and oldn<before_old-.005 and newn<before_new-.005
            rec=dict(step=steps,actual_optimizer_seconds=active,raw_tokens=raw_tokens,role_tokens=role_tokens,old_text_nll=oldn,fresh_text_nll=newn,eligible_for_sft=ok)
            if steps%(a.eval_every*2)==0 or steps>=a.min_steps and active>=a.min_train_seconds:rec["raw_text"]=text_probes(m,tok,groups[("fresh","validation")])
            curve.append(rec);atomic_json(out/"pretrain-progress.json",curve);print("V6 LM VALIDATION",json.dumps(rec,ensure_ascii=False),flush=True)
            checkpoint(out/"lumina10-base-last.pt",m,opt,metadata());last_saved_step=steps
            rank=-(oldn+newn)
            if ok and (best_key is None or rank>best_key):
                best_key=rank;best_step=steps;checkpoint(out/"lumina10-base.pt",m,opt,metadata())
            m.train()
    if last_saved_step!=steps:checkpoint(out/"lumina10-base-last.pt",m,opt,metadata())
    floor=active>=a.min_train_seconds if not a.smoke else active>=1200
    min_steps_met=steps>=a.min_steps
    if not (out/"lumina10-base.pt").exists():shutil.copy2(out/"lumina10-base-last.pt",out/"lumina10-base.pt")
    final_base=load_previous(out/"lumina10-base.pt",th,"pretrain")
    m.load_state_dict(final_base["weights"]);base_after=dict(old_text_nll=score(m,old_eval),fresh_text_nll=score(m,new_eval),raw_text=text_probes(m,tok,groups[("fresh","validation")]))
    pretrain=dict(source_weight_sha=v4hash,old_steps=old_steps,old_tokens=old_tokens,steps_added=steps,tokens_added=tokens,raw_tokens=raw_tokens,role_lm_tokens=role_tokens,
                  actual_optimizer_seconds=active,actual_optimizer_minutes=active/60,minimum_20m_met=floor,minimum_steps_met=min_steps_met,
                  stop_reason=("floor_and_steps" if steps>=a.min_steps and active>=a.min_train_seconds else "bounded_cap"),best_eligible_step=best_step,
                  old_text_nll_before=before_old,fresh_text_nll_before=before_new,selected_base_after=base_after,
                  timer_definition="sum of monotonic per real optimizer update; excludes setup, downloading, corpus tokenization, evaluation, checkpoint writes")
    atomic_json(out/"pretraining.json",pretrain);print("V6 PRETRAIN_DONE",json.dumps(pretrain,ensure_ascii=False),flush=True)
    del opt,final_base
    candidate=None;best_sft=None;checks=None;sft_active=0.;sft_curve=[];decision="V1 retained: base did not pass both heldout gains or actual 20 minute floor"
    # Local smoke executes SFT integration only when expressly requested, never claims real floor.
    if best_step and (floor or a.smoke):
        opt2=torch.optim.AdamW(m.parameters(),lr=7e-5);r=random.Random(169);tok_count=0;best_key=None
        encoded={k:[(z,last_only(tok,d) if len(d)>1 else None) for d in ds if (z:=encode_dialog(tok,d))] for k,ds in bins.items()}
        weights={"address":30,"context":25,"social":15,"human":10,"identity":7,"facts":7,"uncertainty":5,"math":1}
        m.train()
        for i in range(a.sft_steps):
            st=time.monotonic();opt2.zero_grad(set_to_none=True)
            cats=r.choices(list(weights),weights=list(weights.values()),k=a.batch);rows=[]
            for k in cats:
                row,last=r.choice(encoded[k]);rows.append(last if last and r.random()<.65 else row)
            x,y=collate(rows);obj=answer_loss(m,x,y);obj.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt2.step()
            sft_active+=time.monotonic()-st;tok_count+=int((y!=PAD).sum())
            if (i+1)%100==0:print("V6 SFT",i+1,"loss",float(obj.detach()),"actual_optimizer_seconds",sft_active,"tokens",tok_count,flush=True)
            if (i+1)%150==0 or i+1==a.sft_steps:
                now=eval_dev(m,tok,d_eval,old_eval,new_eval);eligible,g=dev_gate(baseline,now);now.update(step=i+1,eligible=eligible,checks=g)
                sft_curve.append(now);atomic_json(out/"intermediate.json",sft_curve);print("V6 SFT_VALIDATION",json.dumps(now,ensure_ascii=False),flush=True)
                rank=(now["fresh_dev"]["passed"],len(known_set(now["known"])),-now["dialog_nll"])
                if eligible and (best_key is None or rank>best_key):
                    best_key=rank;best_sft=i+1
                    checkpoint(out/"candidate-dialog.pt",m,opt2,dict(phase="dialog",steps=i+1,tokens=tok_count,tokenizer_sha256=th,corpus_sha256=effective_sha,source_v4_base_sha=v4hash))
                m.train()
        decision="V1 retained: no eligible fresh informal development improvement"
        if best_sft:
            ck=load_previous(out/"candidate-dialog.pt",th,"dialog");m.load_state_dict(ck["weights"]);candidate=full_eval(m,tok,d_eval,old_eval,new_eval);candidate["step"]=best_sft
            ok,checks=final_gate(baseline,candidate)
            if ok and floor and not a.smoke:
                tmp=out/"selected.tmp";torch.save({k:v for k,v in ck.items() if k!="optimizer"},tmp);tmp.replace(out/"lumina10-dialog-weights.pt")
                decision="V6 accepted: fresh final improvement, no prior audit regression and actual training floor met"
            else:decision="V1 retained: frozen final audit or training-floor gate rejected candidate"
        del opt2
    selected_ck=load_previous(out/"lumina10-dialog-weights.pt",th,"dialog");m.load_state_dict(selected_ck["weights"]);m.eval()
    sh=model_hash(m);selected=baseline if sh==v1hash else candidate
    if selected["weights_sha"]!=sh:raise RuntimeError("Selected weights/report mismatch")
    if sh==v1hash and sha(out/"lumina10-dialog-weights.pt")!=sha(original):raise RuntimeError("Rollback not byte-identical")
    with torch.no_grad():
        x=torch.tensor([[USER,65,66,BOT]])
        torch.testing.assert_close(m(x),m(F.pad(x,(0,1),value=42))[:,:-1],atol=1e-4,rtol=1e-4)
    report=dict(model="Own Lumina 10M V6 language-first",parameters=10105920,config=CONFIG,tokenizer_sha256=th,
                source_v4_base_sha=v4hash,source_v1_dialog_sha=v1hash,rejected_v5_comparator_sha=v5hash,selected_weights_sha=sh,
                selected_file_sha=sha(out/"lumina10-dialog-weights.pt"),pretraining=pretrain,sft_actual_optimizer_seconds=sft_active,
                total_actual_optimizer_seconds=active+sft_active,total_actual_optimizer_minutes=(active+sft_active)/60,
                data=manifest,corpus=clean_counts,corpus_token_counts={str(k):p.tokens for k,p in pools.items()},effective_corpus_sha256=effective_sha,
                fresh_exact_prior_overlap=overlap,baseline_v1=baseline,comparator_v5_rejected=v5_comparator,candidate=candidate,selected=selected,
                decision=decision,final_gate=checks,smoke=a.smoke,readiness="Diagnostic lower bound, own weights only, no runtime canned response.")
    atomic_json(out/"report.json",report);print("V6_FINAL_REPORT",json.dumps(report,ensure_ascii=False),flush=True)
if __name__=="__main__":main()
