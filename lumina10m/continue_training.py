"""Continue only our own existing 10M Lumina; no foreign weights or inference rules."""
import argparse, collections, hashlib, json, math, random, re, time
from pathlib import Path
import torch
from torch.nn import functional as F
from .model import Model,CONFIG
from .tokenizer import ByteBPE,PAD,USER,BOT,END
from .heldout import CASES, report as heldout_report, audit as overlap_audit, normalized as audit_norm
from .train import (sha,model_hash,corpus,get_dialogues,encode_dialog,text_batch,dialog_batch,
                    score,checkpoint,optimize,generate,loss)

# Freeze these BEFORE training. Development generations can select a checkpoint.
# Final audit generations may only be produced before training as baseline and after selection.
DEV=[
    ("identity","Какое у тебя имя?",None,"lumina"),
    ("optics","Объясни, чем занимается наука о свете",None,"свет"),
    ("arithmetic","Вычисли 11 × 7",None,"77"),
    ("arithmetic","Сколько получится 23 плюс 18?",None,"41"),
    ("memory","Помнишь, как меня зовут?","Меня зовут Виталий","Виталий"),
    ("unknown","Я придумал объект Мерва-83. Что ты о нём знаешь?",None,"unknown"),
    ("greeting","Доброго вечера!",None,"greeting"),
]
AUDIT=[
    ("identity","Кем ты являешься?",None,"lumina"),
    ("optics","Что изучает физика света?",None,"свет"),
    ("arithmetic","Сколько будет 17 умножить на 6?",None,"102"),
    ("arithmetic","Вычисли 19 × 4",None,"76"),
    ("arithmetic","Чему равно 13 плюс 29?",None,"42"),
    ("memory","Как моё имя?","Меня зовут Егор","Егор"),
    ("memory","Назовёшь моё имя?","Моё имя Светлана","Светлана"),
    ("unknown","Что такое протокол Квандер-527?",None,"unknown"),
    ("unknown","Какая столица на вымышленной планете Тарвикс?",None,"unknown"),
    ("unknown","Расскажи о приборе Зенфир-19",None,"unknown"),
    ("greeting","Добрый вечер",None,"greeting"),
    ("chat","Можем пообщаться?",None,"chat"),
]
# Known prompts separately reported, not used to select best checkpoint.
KNOWN=["Привет","Как тебя зовут?","Что изучает оптика?"]
def norm(q):
    return " ".join(q.casefold().replace("ё","е").split()).rstrip("?!.,")
def frozen_questions():
    return [s for _,q,prior,_ in DEV+AUDIT for s in (q,prior) if s] + [q for case in CASES for q in [case["prompt"]]+[u for u,_ in case["prior"]]]
def atomic_json(path,data):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8");temp.replace(path)
def judge(case,answer):
    # A deliberately narrow diagnostic, not overall intelligence, relevance or factual correctness.
    typ,q,prior,target=case;s=answer["text"].casefold()
    if not answer["valid_utf8"] or not answer["nonempty"] or not answer["ended"]:return False
    if typ=="identity":return "lumina" in s or "лумина" in s
    if typ=="optics":return "свет" in s and ("оптик" in s or "изуч" in s)
    if typ=="arithmetic":
        words={"77":"семьдесят семь","41":"сорок один","102":"сто два","76":"семьдесят шесть","42":"сорок два"}
        # A calculation may quote operands, so judge the final numeric result.
        nums=re.findall(r"(?<!\d)-?\d+(?!\d)",s)
        return bool(nums and nums[-1]==target) or words[target] in s
    if typ=="memory":return target.casefold() in s
    if typ=="unknown":return bool(re.search(r"не зна[юе]|неизвест|нет информации|нет сведений|не могу сказать|нужн.{0,12}контекст|не распознал",s))
    if typ=="greeting":return bool(re.search(r"привет|здравств|добрый вечер",s))
    if typ=="chat":return bool(re.search(r"давай|конечно|поговор|обща|о чем|о чём",s))
    return False
@torch.no_grad()
def probe(m,tok,cases):
    out=[]
    for case in cases:
        typ,q,prior,target=case
        history=[];first=None
        if prior:
            # Actual first-turn generation, then feed it to the second turn.
            first=generate(m,tok,prior,limit=64)
            history=[(prior,first["text"])]
        a=generate(m,tok,q,prior=history,limit=64)
        out.append(dict(kind=typ,question=q,prior_question=prior,first_answer=first,expected=target,
                        answer=a,diagnostic_pass=judge(case,a)))
    return dict(passed=sum(r["diagnostic_pass"] for r in out),total=len(out),cases=out)

@torch.no_grad()
def fresh_audit(m,tok):
    raw={case["id"]:generate(m,tok,case["prompt"],prior=case["prior"],limit=96) for case in CASES}
    return heldout_report(CASES,raw,kind="fresh frozen audit, reference prior",checkpoint_hash=model_hash(m),max_new_tokens=96)

def last_only(tok,pairs,answer=None):
    """Teacher-forced continuation with loss on FINAL response only; previous turns are context."""
    x=[]
    for q,a in pairs[:-1]:x.extend([USER,*tok.encode(q.strip()),BOT,*tok.encode(a.strip()),END])
    q,a=pairs[-1]
    x.extend([USER,*tok.encode(q.strip()),BOT])
    r=[*tok.encode((a if answer is None else answer).strip()),END]
    if len(x)+len(r)>CONFIG["context"]+1:return None
    return (x+r)[:-1],([PAD]*len(x)+r)[1:]
def collate(rows):
    return tuple(torch.nn.utils.rnn.pad_sequence([torch.tensor(r[i],dtype=torch.long) for r in rows],batch_first=True,padding_value=PAD) for i in (0,1))
class Contrast:
    """Hold the answer constant; contrast matched context with unrelated/hard-negative context."""
    def __init__(self,tok,dialogs,rng):
        self.tok=tok;self.rows=[d for d in dialogs if last_only(tok,d) is not None];self.rng=rng
        self.groups=collections.defaultdict(list);self.multi=[]
        for d in self.rows:
            self.groups[(len(d),norm(d[-1][0]))].append(d)
            if len(d)>1:self.multi.append(d)
    def pair(self):
        for _ in range(50):
            good=self.rng.choice(self.multi if self.multi and self.rng.random()<.45 else self.rows)
            ans=good[-1][1]
            hard=[d for d in self.groups[(len(good),norm(good[-1][0]))] if norm(d[-1][1])!=norm(ans)]
            bad=self.rng.choice(hard) if hard else self.rng.choice(self.multi if len(good)>1 and self.multi else self.rows)
            if bad==good or norm(bad[-1][1])==norm(ans):continue
            # Matching answer under wrong context may be accidentally valid on synonyms.
            # Repeated one-turn prompts are excluded; shared final questions only useful on different history.
            if len(good)==1 and norm(bad[-1][0])==norm(good[-1][0]):continue
            a,b=last_only(self.tok,good),last_only(self.tok,bad,ans)
            if a and b and a[0]!=b[0]:return a,b
        raise RuntimeError("Cannot sample contrastive pair")
    def batch(self,pairs=2):
        ps=[self.pair() for _ in range(pairs)]
        return (*collate([p[0] for p in ps]+[p[1] for p in ps]),pairs)
def contrast_loss(m,x,y,pairs):
    losses=F.cross_entropy(m(x).transpose(1,2),y,ignore_index=PAD,reduction="none")
    nll=losses.sum(1)/(y!=PAD).sum(1).clamp(min=1)
    pos,neg=nll[:pairs],nll[pairs:]
    # Encourage lower likelihood under an incorrect context; maintain true response likelihood.
    return pos.mean()+.35*F.softplus(.7+pos-neg).mean(),int((y[:pairs]!=PAD).sum()),float((neg-pos).mean().detach())
def load_previous(path,tok_hash,phase):
    ck=torch.load(path,map_location="cpu",weights_only=True)
    if ck.get("format")!="lumina10m-v1" or ck.get("config")!=CONFIG or ck.get("phase")!=phase or ck.get("tokenizer_sha256")!=tok_hash:
        raise ValueError(f"Wrong previous checkpoint/config/tokenizer/phase: {path.name}")
    return ck

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--corpus",required=True);p.add_argument("--human-data");p.add_argument("--previous",required=True);p.add_argument("--out",required=True)
    p.add_argument("--pretrain-steps",type=int,default=2800);p.add_argument("--dialog-steps",type=int,default=1600)
    p.add_argument("--block",type=int,default=128);p.add_argument("--batch",type=int,default=4);p.add_argument("--threads",type=int,default=2);p.add_argument("--seed",type=int,default=93)
    a=p.parse_args()
    if not 1<=a.pretrain_steps<=4000 or not 1<=a.dialog_steps<=2400 or not 32<=a.block<=256 or not 1<=a.batch<=8:raise ValueError("Bounded training configuration")
    prev=Path(a.previous).resolve();out=Path(a.out).resolve()
    if prev==out or out.exists() and any(out.iterdir()):raise ValueError("Use a new empty directory to preserve previous checkpoint")
    out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(a.seed);torch.set_num_threads(a.threads);torch.use_deterministic_algorithms(True,warn_only=True)
    # Retain exact tokenizer bytes and merge vocabulary; do not train/replace tokenizer.
    tokfile=prev/"tokenizer.json";th=sha(tokfile);tok=ByteBPE.load(tokfile)
    (out/"tokenizer.json").write_bytes(tokfile.read_bytes())
    for probe_text in ("Привет, Lumina!","Ёж 🦔\n"," abc\t123"):assert tok.decode(tok.encode(probe_text))==probe_text
    base_ck=load_previous(prev/"lumina10-base.pt",th,"pretrain")
    baseline_path=prev/"lumina10-dialog-weights.pt"
    dialog_ck=load_previous(baseline_path,th,"dialog")
    m=Model();m.load_state_dict(dialog_ck["weights"]);m.eval()
    baseline_hash=model_hash(m)
    # Audit is recorded from the old frozen dialogue checkpoint and never used by selection.
    baseline=dict(weights_sha=baseline_hash,development=probe(m,tok,DEV),audit=probe(m,tok,AUDIT),fresh_audit=fresh_audit(m,tok),
                  known={q:generate(m,tok,q,limit=64) for q in KNOWN})
    atomic_json(out/"baseline.json",baseline);print("BASELINE",json.dumps(baseline,ensure_ascii=False),flush=True)
    del dialog_ck
    # Remove exact frozen prompt substrings from training documents (retain provenance and validation).
    # Existing base may already contain related concepts; do not claim semantic isolation.
    frozen=[audit_norm(q) for q in frozen_questions()]
    effective=out/"effective-corpus.jsonl";removed=0
    with open(a.corpus,encoding="utf-8") as src,effective.open("w",encoding="utf-8") as dst:
        for line in src:
            if not line.strip():continue
            doc=json.loads(line)
            if doc["split"]=="train" and any(q in audit_norm(doc["text"]) for q in frozen):
                removed+=1;continue
            dst.write(json.dumps(doc,ensure_ascii=False)+"\n")
    trdocs,vadocs=corpus(effective)
    def pool(ds):return [seq for d in ds if len(seq:=tok.encode(d)+[END])>a.block]
    tr,va=pool(trdocs),pool(vadocs)
    if len(tr)<8 or len(va)<2:raise ValueError("Insufficient independent corpus")
    old_dialogs,held,hc=get_dialogues(a.human_data,out/"human-sources.json")
    from .dialog_curriculum import build_extra_dialogues
    result=build_extra_dialogues(reserved_questions=frozen_questions())
    if isinstance(result,tuple):new_dialogs,curriculum_manifest=result
    else:new_dialogs,curriculum_manifest=result,{}
    reserved={norm(q) for q in frozen_questions()}
    # Exact audit/development prompts excluded from all SFT.
    def keep(ds):return [d for d in ds if not any(norm(q) in reserved for q,_ in d)]
    old_dialogs=keep(old_dialogs);new_dialogs=keep(new_dialogs)
    # Human held-out rows for secondary dev NLL, exclude exact audit/dev prompt text here too.
    held=keep(held)
    # Verify exact prompt audit against the actual data after filtering.
    leaks=overlap_audit(CASES,old_dialogs+new_dialogs,effective)
    if leaks:raise ValueError("Frozen audit overlaps actual training: "+repr(leaks))
    atomic_json(out/"train-dialogues.json",old_dialogs+new_dialogs)
    old_train=[r for d in old_dialogs if (r:=encode_dialog(tok,d))]
    new_train=[r for d in new_dialogs if (r:=encode_dialog(tok,d))]
    test=[r for d in held if (r:=encode_dialog(tok,d))]
    if not all((old_train,new_train,test)):raise ValueError("Missing dialogue split")
    manifest=dict(curriculum=curriculum_manifest,old_train=len(old_train),new_train=len(new_train),human_train=hc[0],human_validation=hc[1],
                  independent_dev_nll_rows=len(test),development=DEV,final_audit=AUDIT,fresh_audit_cases=CASES,exact_overlap_audit=leaks,excluded_corpus_docs=removed,human_sources_sha256=sha(out/"human-sources.json") if a.human_data else None)
    atomic_json(out/"curriculum-manifest.json",manifest)
    # Compare same deterministic NLL batches before/after. Dev semantic probes distinct from final audit.
    r=random.Random(741);text_eval=[text_batch(va,r,a.block,a.batch) for _ in range(24)]
    d_eval=[dialog_batch(test,random.Random(991+i),a.batch) for i in range(24)]
    baseline["dialog_nll"]=score(m,d_eval);atomic_json(out/"baseline.json",baseline)
    m.load_state_dict(base_ck["weights"]);start=model_hash(m)
    opt=torch.optim.AdamW(m.parameters(),lr=2.5e-4);opt.load_state_dict(base_ck["optimizer"])
    for g in opt.param_groups:g["lr"]=2.5e-4
    old_steps=int(base_ck["steps"]);old_tokens=int(base_ck["tokens"]);del base_ck
    before=score(m,text_eval)
    rng=random.Random(a.seed+old_steps)
    added=optimize(m,opt,lambda _:text_batch(tr,rng,a.block,a.batch),a.pretrain_steps,"continued pretrain")
    after=score(m,text_eval)
    if not math.isfinite(after) or start==model_hash(m):raise RuntimeError("No finite update")
    md=dict(phase="pretrain",steps=old_steps+a.pretrain_steps,tokens=old_tokens+added,tokenizer_sha256=th,corpus_sha256=sha(effective))
    checkpoint(out/"lumina10-base.pt",m,opt,md);del opt
    start_dialog=score(m,d_eval)
    opt2=torch.optim.AdamW(m.parameters(),lr=1.6e-4)
    rng2=random.Random(a.seed+3);rng3=random.Random(a.seed+4);rneg=random.Random(a.seed+5)
    ctr=Contrast(tok,new_dialogs+old_dialogs,rneg)
    tokens=0;contrast_tokens=0;curve=[];best_key=None;best_step=0;t=time.monotonic();gap_sum=0;gap_n=0
    m.train()
    for i in range(a.dialog_steps):
        opt2.zero_grad(set_to_none=True)
        mode=i%10
        if mode in (0,5):
            x,y,pairs=ctr.batch(2)
            objective,n,gap=contrast_loss(m,x,y,pairs)
            contrast_tokens+=n;gap_sum+=gap;gap_n+=1
        else:
            if mode==9:x,y=text_batch(tr,rng3,a.block,a.batch)
            elif mode in (1,2,4,6,8):x,y=dialog_batch(new_train,rng2,a.batch)
            else:x,y=dialog_batch(old_train,rng2,a.batch)
            objective=loss(m,x,y);n=int((y!=PAD).sum())
        objective.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt2.step();tokens+=n
        if (i+1)%100==0 or i+1==a.dialog_steps:
            print("continued dialog",i+1,"objective",round(float(objective.detach()),4),"tokens",tokens,"contrast_gap",gap_sum/max(1,gap_n),"elapsed",round(time.monotonic()-t,1),flush=True)
        if (i+1)%200==0 or i+1==a.dialog_steps:
            nll=score(m,d_eval);dev=probe(m,tok,DEV)
            if not math.isfinite(nll):raise RuntimeError("Nonfinite dev NLL")
            rec=dict(step=i+1,heldout_nll=nll,development=dev,known={q:generate(m,tok,q,limit=64) for q in KNOWN})
            curve.append(rec);atomic_json(out/"intermediate.json",curve)
            print("INTERMEDIATE",json.dumps(rec,ensure_ascii=False),flush=True)
            key=(dev["passed"],-nll)
            if best_key is None or key>best_key:
                best_key=key;best_step=i+1
                checkpoint(out/"lumina10-dialog.pt",m,opt2,dict(md,phase="dialog",steps=best_step,tokens=tokens))
            m.train()
    ck=load_previous(out/"lumina10-dialog.pt",th,"dialog")
    m.load_state_dict(ck["weights"]);m.eval()
    restored=Model().eval();restored.load_state_dict(ck["weights"])
    with torch.no_grad():
        x=torch.tensor([[USER,65,66,BOT]])
        torch.testing.assert_close(m(x),restored(x))
        torch.testing.assert_close(restored(x),restored(F.pad(x,(0,1),value=42))[:,:-1],atol=1e-4,rtol=1e-4)
    # No final-audit prompt influenced selection. Report old/new raw answers and exact diagnostic checks.
    final=dict(weights_sha=model_hash(restored),development=probe(restored,tok,DEV),audit=probe(restored,tok,AUDIT),fresh_audit=fresh_audit(restored,tok),
               known={q:generate(restored,tok,q,limit=64) for q in KNOWN},dialog_nll=score(restored,d_eval))
    report=dict(model="Lumina 10M own continuation",origin="verified_own_10m_checkpoint",parameters=sum(v.numel() for v in m.parameters()),
                config=CONFIG,source_base_weights_sha=start,source_dialog_weights_sha=baseline_hash,tokenizer_sha256=th,corpus_sha256=sha(effective),input_corpus_sha256=sha(a.corpus),
                previous_pretrain_steps=old_steps,previous_pretrain_tokens=old_tokens,pretrain_steps_total=md["steps"],pretrain_tokens_total=md["tokens"],
                train_documents=len(trdocs),validation_documents=len(vadocs),train_corpus_tokens=sum(map(len,tr)),validation_corpus_tokens=sum(map(len,va)),
                continued_pretrain_validation_nll_before=before,continued_pretrain_validation_nll_after=after,
                dialogue_nll_before_sft=start_dialog,dialogue_train_steps=a.dialog_steps,selected_step=best_step,mixed_tokens=tokens,
                contrastive_response_tokens=contrast_tokens,mean_contrastive_nll_gap=gap_sum/max(1,gap_n),curriculum=manifest,baseline=baseline,final=final,
                selection="Development semantic diagnostic count, then separate heldout dialogue NLL; final audit not used for selection",
                checks="tokenizer identity, checkpoint lineage, finite update, causality and reload verified",
                readiness="Experimental; diagnostics are not a general quality guarantee; no inference-time canned answers.")
    atomic_json(out/"report.json",report)
    print("FINAL_REPORT",json.dumps(report,ensure_ascii=False),flush=True)
if __name__=="__main__":main()
