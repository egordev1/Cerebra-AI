"""V4: broader conditional pretraining, then conservative SFT, all our own 10M.

Starting checkpoint is V2 own BASE. Serving fallback is original V1 own dialogue.
Fresh preregistered dev/audit prompts; old audits only final safety gates.
"""
import argparse, array, bisect, collections, functools, hashlib, json, math, random, re, shutil, time
from pathlib import Path
import torch
from torch.nn import functional as F
from .model import Model,CONFIG
from .tokenizer import ByteBPE,PAD,USER,BOT,END,START,chunks,merge
from .train import sha,model_hash,corpus,get_dialogues,encode_dialog,dialog_batch,score,checkpoint,generate,loss
from .continue_training import (DEV as OLD_DEV,AUDIT as OLD_AUDIT,probe,fresh_audit,frozen_questions,norm,
                                last_only,collate,atomic_json,load_previous)
from .heldout import CASES,normalized as audit_norm
from .v3_finetune import EXPECTED_DIALOG_HASH,known_probes,known_set

# V4 dev and fresh test are different from each other and from V1/V2/V3 probes.
DEV4=[
 ("greeting","Здорово! Ты тут?",None,r"привет|здравств|здесь"),
 ("identity","С кем я веду этот диалог?",None,r"lumina|лумина"),
 ("knowledge","Зачем используют термометр?",None,r"температур"),
 ("math","Сложи 21 и 18; какой итог?",None,r"(?<!\d)39(?!\d)|тридцать девять"),
 ("math","Вычисли произведение 22 и 6.",None,r"(?<!\d)132(?!\d)|сто тридцать два"),
 ("context","С каким именем я представился?","Меня зовут Левон",r"левон"),
 ("uncertainty","Что такое прибор Лапвис-426?",None,r"я не зна|мне неизвест|нет информац|не могу (?:ответить|подтвердить)|вымышлен"),
]
AUDIT4=[
 ("greeting","Хорошего утра тебе!",None,r"доброе утро|привет|спасибо|хорош"),
 ("identity","Как называется нейросеть, которая мне отвечает?",None,r"lumina|лумина"),
 ("identity","Расскажи, кто ты и как тебя именовать.",None,r"lumina|лумина"),
 ("knowledge","Что позволяет увидеть микроскоп?",None,r"увелич|мелк|маленьк"),
 ("knowledge","Для чего в сети служит маршрутизатор?",None,r"пакет|маршрут|сет"),
 ("knowledge","Из-за чего на небе появляется радуга?",None,r"свет|прелом|капл"),
 ("math","Какова сумма 29 и 37?",None,r"(?<!\d)66(?!\d)|шестьдесят шесть"),
 ("math","Сколько будет 23 умножить на 4?",None,r"(?<!\d)92(?!\d)|девяносто два"),
 ("math","Отними 26 от 73.",None,r"(?<!\d)47(?!\d)|сорок семь"),
 ("math","Раздели 182 на 14.",None,r"(?<!\d)13(?!\d)|тринадцать"),
 ("context","Назови имя, которое я сообщил ранее.","Я представлюсь: Эмиль",r"эмиль"),
 ("context","Какое имя я назвала в начале?","Называй меня Аделина",r"аделина"),
 ("uncertainty","Где находится вымышленная станция Невалис-812?",None,r"вымышлен|не существ|я не зна|мне неизвест|нет информац"),
 ("uncertainty","Опиши устройство прибора Вормикс-702.",None,r"я не зна|мне неизвест|нет информац|не могу (?:ответить|подтвердить)|вымышлен"),
]
MATH_TARGETS={"Сложи 21 и 18; какой итог?":39,"Вычисли произведение 22 и 6.":132,
              "Какова сумма 29 и 37?":66,"Сколько будет 23 умножить на 4?":92,
              "Отними 26 от 73.":47,"Раздели 182 на 14.":13}
def reserve():
    return frozen_questions()+[p for _,q,prior,_ in DEV4+AUDIT4 for p in (q,prior) if p]
def hold_prompt(q):
    return norm(q) in {norm(p) for p in reserve()}
def fresh_probe(m,tok,cases):
    rows=[]
    for typ,q,prior,required in cases:
        history=[];first=None
        if prior:
            first=generate(m,tok,prior,limit=64);history=[(prior,first["text"])]
        a=generate(m,tok,q,prior=history,limit=80)
        s=a["text"].casefold()
        integrity=a["valid_utf8"] and a["nonempty"] and a["ended"] and "\ufffd" not in s
        words=re.findall(r"\w+",s);repeat=any(words[i]==words[i+1]==words[i+2]==words[i+3] for i in range(len(words)-3))
        minimum=bool(re.search(required,s))
        if typ=="identity":minimum &= not bool(re.search(r"chatgpt|qwen|claude|openai",s))
        if typ=="math":
            nums=re.findall(r"(?<!\d)-?\d+(?!\d)",s)
            # If it outputs numeric statements, the final result must be right.
            if nums:minimum &= int(nums[-1])==MATH_TARGETS[q]
        rows.append(dict(kind=typ,prompt=q,prior_question=prior,first_answer=first,required=required,
                         generation=a,integrity=bool(integrity),repetition=repeat,passed=bool(integrity and minimum and not repeat)))
    return dict(passed=sum(r["passed"] for r in rows),total=len(rows),rows=rows)
def devset(p):return {i for i,r in enumerate(p["rows"]) if r["passed"]}
class FastEncoder:
    """Same existing own BPE, with cache for repeated byte pieces; no tokenizer update."""
    def __init__(self,tok):
        self.tok=tok
        @functools.lru_cache(maxsize=65536)
        def piece(raw):
            seq=tuple(raw)
            while len(seq)>=2:
                p=min(zip(seq,seq[1:]),key=lambda q:tok.ranks.get(q,10**9))
                rank=tok.ranks.get(p)
                if rank is None:break
                seq=merge(seq,p,START+rank)
            return seq
        self.piece=piece
    def encode(self,text):return [i for piece in chunks(text) for i in self.piece(piece)]
class SpanPool:
    """Document-boundary preserving, sample uniformly across all valid start positions."""
    def __init__(self,docs,enc,block):
        self.block=block;self.rows=[];self.ends=[];n=0;self.tokens=0
        for d in docs:
            seq=array.array("H",enc.encode(d)+[END])
            if len(seq)<=block:continue
            self.rows.append(seq);n+=len(seq)-block;self.ends.append(n);self.tokens+=len(seq)
        if not n:raise ValueError("No documents long enough for context")
        self.starts=n
    def batch(self,rng,batch):
        cases=[]
        for _ in range(batch):
            p=rng.randrange(self.starts);j=bisect.bisect_right(self.ends,p)
            off=p-(self.ends[j-1] if j else 0)
            cases.append(list(self.rows[j][off:off+self.block+1]))
        t=torch.tensor(cases,dtype=torch.long)
        return t[:,:-1],t[:,1:]
def weighted_dialog(tok,pairs):
    """Dialogue LM: predict USER text too at 0.15 weight, assistant content at full strength."""
    ids=[];w=[]
    for q,a in pairs:
        u=[USER,*tok.encode(q.strip()),BOT];r=[*tok.encode(a.strip()),END]
        ids.extend(u+r);w.extend([.15]*len(u)+[1.]*len(r))
    if not 2<=len(ids)<=CONFIG["context"]+1:return None
    return ids[:-1],ids[1:],w[1:]
def weighted_batch(rows,rng,b):
    chosen=[rng.choice(rows) for _ in range(b)]
    x,y=collate([(r[0],r[1]) for r in chosen])
    w=torch.nn.utils.rnn.pad_sequence([torch.tensor(r[2],dtype=torch.float32) for r in chosen],batch_first=True,padding_value=0)
    return x,y,w
def weighted_loss(m,x,y,w):
    nll=F.cross_entropy(m(x).transpose(1,2),y,ignore_index=PAD,reduction="none")
    # Per-dialogue weighting avoids over-emphasizing the longest document.
    return ((nll*w).sum(1)/w.sum(1).clamp(min=1)).mean()
def answer_loss(m,x,y):
    nll=F.cross_entropy(m(x).transpose(1,2),y,ignore_index=PAD,reduction="none")
    return (nll.sum(1)/(y!=PAD).sum(1).clamp(min=1)).mean()
def article_qa(docs,reserved,cap=1800):
    """Grounded extractive Q&A, not LLM-generated text. Preserve exact lead and source IDs."""
    candidates=[]
    for d in docs:
        if not d["id"].startswith("wiki:") or d["split"]!="train":continue
        title=d["id"].split(":",1)[1]
        if not title or len(title)>55 or "(" in title or ")" in title or not re.search(r"[а-яё]",title,re.I):continue
        # Only a self-contained, readable first sentence with definitional punctuation.
        sent=re.split(r"(?<=[.!?])\s+",d["text"].strip(),maxsplit=1)[0].strip()
        if not 45<=len(sent)<=240 or not sent.endswith((".","!","?")) or " — " not in sent:continue
        if re.search(r"<[^>]{1,60}>|\(\s*(?:или)?\s*\)|\{[^}]*\}|\[\s*\]",sent):continue
        if re.search(r"\b[А-ЯЁA-Z]\.$|\b(?:г|в|им|напр|рис|см)\.$",sent):continue
        if re.search(r"сражен|военн|\bвойн|оружи|убийств|самоубий|наркот|взрыв|террор|эрот",title+" "+sent,re.I):continue
        subject=sent.split(" — ",1)[0].casefold()
        if title.casefold() not in subject:continue
        if re.search(r"https?://|\b[^\s]+@[^\s]+\.[^\s]+\b|\[\d+\]",sent):continue
        if " — " in sent and len(sent.split(" — ",1)[0])>70:continue
        ident=d["id"];h=int(hashlib.sha256(ident.encode()).hexdigest()[:8],16)
        q=[f"Что такое {title}?",f"Дай определение: {title}.",f"Кратко объясни термин «{title}»."][h%3]
        if norm(q) in reserved:continue
        candidates.append((h,[(q,sent)],dict(id=ident,question=q,source=d.get("revision_url",d.get("url")),license=d.get("license"),
                                           source_sha256=d.get("sha256"),answer_sha256=hashlib.sha256(sent.encode()).hexdigest(),method="exact first-sentence extract")))
    candidates.sort(key=lambda t:t[0])
    rows=candidates[:cap]
    return [x[1] for x in rows],[x[2] for x in rows]
def old_audit(m,tok):return dict(original=probe(m,tok,OLD_AUDIT),frozen=fresh_audit(m,tok))
def eval_dev(m,tok,d_eval,t_eval):
    return dict(weights_sha=model_hash(m),fresh_dev=fresh_probe(m,tok,DEV4),known=known_probes(m,tok),
                dialog_nll=score(m,d_eval),text_nll=score(m,t_eval))
def evaluate_audits(m,tok):
    return dict(fresh_audit=fresh_probe(m,tok,AUDIT4),old_safety=old_audit(m,tok))
def dev_gate(base,now):
    checks=dict(strict_fresh_dev_gain=now["fresh_dev"]["passed"]>base["fresh_dev"]["passed"],
                preserve_v1_dev=devset(base["fresh_dev"])<=devset(now["fresh_dev"]),
                preserve_known=known_set(base["known"])<=known_set(now["known"]),
                dialog_nll_guard=math.isfinite(now["dialog_nll"]) and now["dialog_nll"]<=base["dialog_nll"]+.03,
                text_nll_guard=math.isfinite(now["text_nll"]) and now["text_nll"]<=base["text_nll"]+.15)
    return all(checks.values()),checks
def final_gate(base,now):
    checks=dict(fresh_strict_gain=now["fresh_audit"]["passed"]>base["fresh_audit"]["passed"],
                original_no_regress=now["old_safety"]["original"]["passed"]>=base["old_safety"]["original"]["passed"],
                frozen_no_regress=now["old_safety"]["frozen"]["passed"]>=base["old_safety"]["frozen"]["passed"])
    return all(checks.values()),checks
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--corpus",required=True);p.add_argument("--human-data",required=True);p.add_argument("--human2-data",required=True)
    p.add_argument("--previous",required=True,help="V1 artifact for safety baseline");p.add_argument("--base-v2",required=True,help="Own V2 continued BASE checkpoint or artifact directory")
    p.add_argument("--out",required=True);p.add_argument("--pretrain-steps",type=int,default=4500);p.add_argument("--sft-steps",type=int,default=1300)
    p.add_argument("--block",type=int,default=128);p.add_argument("--batch",type=int,default=4);p.add_argument("--threads",type=int,default=2);p.add_argument("--seed",type=int,default=124)
    p.add_argument("--eval-every",type=int,default=200);a=p.parse_args()
    if not 1<=a.pretrain_steps<=5500 or not 1<=a.sft_steps<=1800 or not 32<=a.block<=192 or not 1<=a.batch<=6 or not 25<=a.eval_every<=400:raise ValueError("Bounded training")
    prev=Path(a.previous).resolve();out=Path(a.out).resolve();basepath=Path(a.base_v2).resolve()
    if basepath.is_dir():basepath=basepath/"lumina10-base.pt"
    if out==prev or out==basepath.parent or out.exists() and any(out.iterdir()):raise ValueError("Use separate empty directory")
    out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(a.seed);torch.set_num_threads(a.threads);torch.use_deterministic_algorithms(True,warn_only=True)
    tokpath=prev/"tokenizer.json";th=sha(tokpath);tok=ByteBPE.load(tokpath);enc=FastEncoder(tok)
    (out/"tokenizer.json").write_bytes(tokpath.read_bytes())
    for q in ["Привет, Lumina!","Ёж 🦔\n"," abc\t123"]:assert enc.encode(q)==tok.encode(q)
    original=prev/"lumina10-dialog-weights.pt";ck=load_previous(original,th,"dialog")
    m=Model();m.load_state_dict(ck["weights"]);v1hash=model_hash(m)
    if v1hash!=EXPECTED_DIALOG_HASH:raise ValueError("Need V1 original best safety checkpoint")
    del ck
    shutil.copy2(original,out/"lumina10-dialog-weights.pt")
    baseck=load_previous(basepath,th,"pretrain")
    if int(baseck["steps"])!=4800 or int(baseck["tokens"])!=2457600:raise ValueError("Need verified V2 BASE (4800 steps, 2,457,600 tokens)")
    # Prior V2 artifact included exact dialogue and corpus manifests; verify our fresh
    # prompts did not already appear verbatim in prior training materials.
    prior_dialogues=json.loads((basepath.parent/"train-dialogues.json").read_text(encoding="utf-8"))
    prior_questions={audit_norm(q) for d in prior_dialogues for q,_ in d}
    prior_texts=[audit_norm(d["text"]) for line in (basepath.parent/"effective-corpus.jsonl").read_text(encoding="utf-8").splitlines() if line.strip() and (d:=json.loads(line))["split"]=="train"]
    fresh=[audit_norm(p) for _,q,prior,_ in DEV4+AUDIT4 for p in (q,prior) if p]
    prior_hits=[q for q in fresh if q in prior_questions or any(q in text for text in prior_texts)]
    if prior_hits:raise ValueError("Fresh probe occurs verbatim in prior V2 training: "+repr(prior_hits))
    del prior_dialogues,prior_questions,prior_texts
    # Filter old AND fresh frozen prompts before deriving source-grounded pairs.
    frozen=[audit_norm(q) for q in reserve()];reserved={norm(q) for q in reserve()}
    effective=out/"effective-corpus.jsonl";docs=[];removed=0;cleaned=0
    with open(a.corpus,encoding="utf-8") as src,effective.open("w",encoding="utf-8") as dst:
        for line in src:
            if not line.strip():continue
            d=json.loads(line)
            # Pinned Wiki extracts contain <TAG> placeholders left by source conversion.
            # Remove markers identically on train/validation; retain attribution and source digest.
            original_text=d["text"]
            cleaned_text=re.sub(r"</?TAG>|\(\s*\)", "", original_text)
            if cleaned_text!=original_text:
                cleaned+=1;d["source_text_sha256"]=hashlib.sha256(original_text.encode()).hexdigest()
                d["text"]=cleaned_text;d["sha256"]=hashlib.sha256(cleaned_text.encode()).hexdigest()
                d["v4_transform"]="Removed source-conversion TAG placeholders/empty parentheses"
            normalized_text=audit_norm(d["text"]) if d["split"]=="train" else ""
            if d["split"]=="train" and any(q in normalized_text for q in frozen):
                removed+=1;continue
            docs.append(d);dst.write(json.dumps(d,ensure_ascii=False)+"\n")
    trdocs,vadocs=corpus(effective)
    tr=SpanPool(trdocs,enc,a.block);va=SpanPool(vadocs,enc,a.block)
    print("V4 CORPUS",len(trdocs),len(vadocs),tr.tokens,va.tokens,"cached BPE",enc.piece.cache_info(),flush=True)
    if len(tr.rows)<8 or len(va.rows)<2:raise ValueError("Too few independent documents")
    old,held,hc=get_dialogues(a.human_data,out/"human-sources.json")
    from .human_v4 import additional_human
    h2train,h2val=additional_human(a.human2_data,out/"human-sources.json",out/"human2-sources.json")
    # Keep both verified human datasets in one sampling bucket. Otherwise the tiny new
    # OASST2-only pool would be over-replayed and risk the V3 rote overfit again.
    from lumina.human_dialogs import build_human
    h1train,_=build_human(a.human_data,out/"human1-bucket-sources.json")
    dialogue_key=lambda d:json.dumps(d,ensure_ascii=False,separators=(",",":"))
    human_keys={dialogue_key(d) for d in h1train}
    old=[d for d in old if dialogue_key(d) not in human_keys]
    real_human=h1train+h2train
    from .dialog_curriculum import build_extra_dialogues
    curriculum,cm=build_extra_dialogues(reserved_questions=reserve())
    grounded,gm=article_qa(docs,reserved)
    keep=lambda ds:[d for d in ds if not any(norm(q) in reserved for q,_ in d)]
    buckets_dialog=dict(old=keep(old),human=keep(real_human),curriculum=keep(curriculum),grounded=keep(grounded))
    held=keep(held+h2val)
    # Strict exact question separation between human dialogue training and held-out subset.
    held_q={norm(q) for d in held for q,_ in d}
    for k,ds in buckets_dialog.items():buckets_dialog[k]=[d for d in ds if not any(norm(q) in held_q for q,_ in d)]
    all_dialog=[d for ds in buckets_dialog.values() for d in ds]
    atomic_json(out/"train-dialogues.json",all_dialog);atomic_json(out/"grounded-sources.json",gm)
    # Audit previous frozen suite too. Fresh prompts filtered by exact normalized match above.
    for d in all_dialog:
        if any(norm(q) in reserved or audit_norm(q) in frozen for q,_ in d):raise ValueError("Frozen prompt leakage")
    buckets={k:[r for d in ds if (r:=encode_dialog(tok,d))] for k,ds in buckets_dialog.items()}
    weighted={k:[r for d in ds if (r:=weighted_dialog(tok,d))] for k,ds in buckets_dialog.items()}
    drows=[r for d in held if (r:=encode_dialog(tok,d))]
    if not buckets["human"] or not buckets["grounded"] or not drows:raise ValueError("Missing new human data/grounded QA/heldout split")
    r=random.Random(741);t_eval=[va.batch(r,a.batch) for _ in range(32)]
    d_eval=[dialog_batch(drows,random.Random(991+i),a.batch) for i in range(32)]
    baseline=eval_dev(m,tok,d_eval,t_eval);baseline.update(evaluate_audits(m,tok))
    atomic_json(out/"baseline.json",baseline);print("V4_BASELINE",json.dumps(baseline,ensure_ascii=False),flush=True)
    m.load_state_dict(baseck["weights"]);basehash=model_hash(m)
    opt=torch.optim.AdamW(m.parameters(),lr=2.2e-4);opt.load_state_dict(baseck["optimizer"])
    for g in opt.param_groups:g["lr"]=2.2e-4
    old_steps=int(baseck["steps"]);old_tokens=int(baseck["tokens"]);del baseck
    before=score(m,t_eval);rng=random.Random(a.seed+7);rng2=random.Random(a.seed+8)
    total=0;response_tokens=0;weighted_tokens=0;raw_tokens=0;start=time.monotonic();curves=[]
    # 75% broad article text, 15% human/grounded response-only conditional LM,
    # 10% role-tagged conversational language modeling, prompts at weight .15.
    weights={"human":35,"grounded":45,"old":15,"curriculum":5}
    def choose():return rng2.choices(list(weights),weights=list(weights.values()),k=1)[0]
    m.train()
    for i in range(a.pretrain_steps):
        opt.zero_grad(set_to_none=True);mode=i%20
        if mode<15:
            x,y=tr.batch(rng,a.batch);obj=loss(m,x,y);n=int((y!=PAD).sum());raw_tokens+=n
        elif mode<18:
            x,y=dialog_batch(buckets[choose()],rng2,a.batch);obj=answer_loss(m,x,y);n=int((y!=PAD).sum());response_tokens+=n
        else:
            x,y,w=weighted_batch(weighted[choose()],rng2,a.batch);obj=weighted_loss(m,x,y,w);n=int((w>0).sum());weighted_tokens+=n
        obj.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step();total+=n
        if (i+1)%100==0 or i+1==a.pretrain_steps:print("V4 PRETRAIN",i+1,"nll",float(obj.detach()),"tokens",total,"elapsed",round(time.monotonic()-start,1),flush=True)
        if (i+1)%500==0 or i+1==a.pretrain_steps:
            val=score(m,t_eval);curves.append(dict(step=i+1,text_nll=val));atomic_json(out/"pretrain-progress.json",curves)
            print("V4 TEXT_VALIDATION",i+1,val,flush=True);m.train()
    after=score(m,t_eval)
    if not math.isfinite(after) or model_hash(m)==basehash:raise RuntimeError("No finite own update")
    md=dict(phase="pretrain",steps=old_steps+a.pretrain_steps,tokens=old_tokens+total,tokenizer_sha256=th,corpus_sha256=sha(effective),
            source_v2_base_sha=basehash,training_mode="v4 mixed conditional pretraining")
    checkpoint(out/"lumina10-base.pt",m,opt,md);del opt
    pretraining=dict(source_v2_base_sha=basehash,source_v2_file_sha=sha(basepath),old_steps=old_steps,old_tokens=old_tokens,
                     steps=md["steps"],tokens=md["tokens"],raw_tokens=raw_tokens,conditional_response_tokens=response_tokens,
                     weighted_dialogue_tokens=weighted_tokens,text_nll_before=before,text_nll_after=after)
    atomic_json(out/"pretraining.json",pretraining)
    # SFT: retain real diverse human Q→A and grounded QA; strengthen role/context structure
    # without V2 contrastive penalty or over-sampling a handful of rote arithmetic pairs.
    opt=torch.optim.AdamW(m.parameters(),lr=9e-5);r=random.Random(a.seed+9)
    sft_weights={"human":30,"grounded":35,"old":20,"curriculum":15}
    best_step=0;best_key=None;tokens=0;curve=[];sample=collections.Counter();t=time.monotonic();m.train()
    for i in range(a.sft_steps):
        opt.zero_grad(set_to_none=True)
        if i%10==9:
            x,y=tr.batch(r,a.batch);obj=loss(m,x,y);sample["text_replay"]+=a.batch
        else:
            cat=r.choices(list(sft_weights),weights=list(sft_weights.values()),k=1)[0];sample[cat]+=a.batch
            # Actual assistant answer supervision; final-turn-only for a subset of long dialogues.
            ds=buckets_dialog[cat];picked=[r.choice(ds) for _ in range(a.batch)];rows=[]
            for d in picked:
                e=last_only(tok,d) if len(d)>1 and r.random()<.5 else encode_dialog(tok,d)
                rows.append(e if e else r.choice(buckets[cat]))
            x,y=collate(rows);obj=answer_loss(m,x,y)
        obj.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step();tokens+=int((y!=PAD).sum())
        if (i+1)%100==0 or i+1==a.sft_steps:print("V4 SFT",i+1,float(obj.detach()),"tokens",tokens,"elapsed",round(time.monotonic()-t,1),flush=True)
        if (i+1)%a.eval_every==0 or i+1==a.sft_steps:
            now=eval_dev(m,tok,d_eval,t_eval);eligible,checks=dev_gate(baseline,now)
            now.update(step=i+1,eligible=eligible,checks=checks);curve.append(now);atomic_json(out/"intermediate.json",curve)
            print("V4_INTERMEDIATE",json.dumps(now,ensure_ascii=False),flush=True)
            key=(now["fresh_dev"]["passed"],len(known_set(now["known"])),-now["dialog_nll"],-now["text_nll"])
            if eligible and (best_key is None or key>best_key):
                best_key=key;best_step=i+1;checkpoint(out/"candidate-dialog.pt",m,opt,dict(md,phase="dialog",steps=best_step,tokens=tokens))
            m.train()
    candidate=None;decision="V1 retained: no eligible fresh development improvement";checks=None
    if best_step:
        candidate_ck=load_previous(out/"candidate-dialog.pt",th,"dialog");m.load_state_dict(candidate_ck["weights"]);m.eval()
        candidate=eval_dev(m,tok,d_eval,t_eval);candidate.update(evaluate_audits(m,tok));candidate["step"]=best_step
        ok,checks=final_gate(baseline,candidate)
        if ok:
            selected={k:v for k,v in candidate_ck.items() if k!="optimizer"};temp=out/"selected-dialog.tmp"
            torch.save(selected,temp);temp.replace(out/"lumina10-dialog-weights.pt")
            decision="V4 accepted: fresh final improvement and no old safety regression"
        else:decision="V1 retained: frozen final audit gate rejected candidate"
    selected_ck=load_previous(out/"lumina10-dialog-weights.pt",th,"dialog")
    m.load_state_dict(selected_ck["weights"]);m.eval()
    with torch.no_grad():
        x=torch.tensor([[USER,65,66,BOT]])
        torch.testing.assert_close(m(x),m(F.pad(x,(0,1),value=42))[:,:-1],atol=1e-4,rtol=1e-4)
    sh=model_hash(m);selected=baseline if sh==v1hash else candidate
    if selected["weights_sha"]!=sh:raise RuntimeError("Selected weights/report mismatch")
    if sh==v1hash and sha(out/"lumina10-dialog-weights.pt")!=sha(original):raise RuntimeError("V1 rollback not byte-identical")
    report=dict(model="Own Lumina 10M V4 broad conditional continuation",parameters=sum(z.numel() for z in m.parameters()),config=CONFIG,
                source_v1_dialog_sha=v1hash,source_v1_file_sha=sha(original),selected_weights_sha=sh,selected_file_sha=sha(out/"lumina10-dialog-weights.pt"),
                tokenizer_sha256=th,pretraining=pretraining,corpus=dict(input_sha=sha(a.corpus),effective_sha=sha(effective),train_documents=len(trdocs),validation_documents=len(vadocs),train_tokens=tr.tokens,validation_tokens=va.tokens,removed=removed,cleaned_source_markers=cleaned),
                dialogue=dict(bucket_sizes={k:len(v) for k,v in buckets.items()},old_human_train=hc[0],old_human_val=hc[1],new_human_train=len(h2train),new_human_val=len(h2val),grounded=len(gm),curriculum=cm,heldout_nll_rows=len(drows),weights=sft_weights,sample_counts=dict(sample),sft_steps=a.sft_steps,tokens=tokens,best_step=best_step),
                decision=decision,final_gate=checks,baseline=baseline,candidate=candidate,selected=selected,
                fresh_exact_overlap_prior=prior_hits,checks="Own V1 safety and own V2-base lineage, unchanged tokenizer, fresh reserved prompts, finite updates, causal test, byte-identical fallback",
                readiness="Diagnostic lower bound, no inference-time canned answers.")
    atomic_json(out/"report.json",report);print("V4_FINAL_REPORT",json.dumps(report,ensure_ascii=False),flush=True)
if __name__=="__main__":main()
