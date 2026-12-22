"""V5 controlled two-start dialogue-only experiment; own 10.1M weights."""
import argparse,collections,hashlib,json,math,random,re,shutil,time
from pathlib import Path
import torch
from torch.nn import functional as F
from .model import Model,CONFIG
from .tokenizer import ByteBPE,PAD,USER,BOT,END
from .train import sha,model_hash,encode_dialog,dialog_batch,score,checkpoint,generate
from .continue_training import atomic_json,last_only,collate,load_previous
from .v3_finetune import EXPECTED_DIALOG_HASH,known_probes,known_set
from .v4_train import reserve as prior_reserve,evaluate_audits,FastEncoder,SpanPool
from .heldout import normalized
from .v5_data import build,key

DEV=[
 ("greeting","Привет, есть минутка?",None,r"привет|здравств|здесь|конечно"),
 ("identity","Скажи, как тебя именуют?",None,r"lumina|лумина"),
 ("social","Хочу просто поговорить, не знаю с чего начать.",None,r"поговор|расскажи|конечно|давай"),
 ("facts","Для чего в компьютере оперативная память?",None,r"памят|данн|времен"),
 ("context","Можешь повторить моё имя?","Я представлюсь: Илларион",r"илларион"),
 ("context","Как зовётся кошка?","Кошка зовётся Мирабель",r"мирабель"),
 ("unknown","Я выдумал материал Луртин-912. Знаешь его свойства?",None,r"не знаю|неизвест|нет информац|вымышлен"),
]
AUDIT=[
 ("greeting","Привет тебе, доброе настроение!",None,r"привет|здравств|спасиб"),
 ("identity","С каким именем ты работаешь в этом чате?",None,r"lumina|лумина"),
 ("identity","Ты кто в проекте Cerebra?",None,r"lumina|лумина"),
 ("social","Мне хочется немного отвлечься, побеседуем?",None,r"поговор|давай|конечно|расскажи"),
 ("social","Я наконец закончил трудную задачу!",None,r"поздрав|молодец|здорово|хорош|отлич"),
 ("facts","В каком устройстве выполняются команды программы?",None,r"процессор|cpu"),
 ("facts","Какой прибор увеличивает очень маленькие объекты?",None,r"микроскоп"),
 ("facts","Что означает количество кадров за секунду?",None,r"fps|частот|кадр"),
 ("context","Какое имя я только что назвал?","В этом разговоре зови меня Савелий",r"савелий"),
 ("context","Напомни имя моего питомца.","У меня есть кот Мальвик",r"мальвик"),
 ("context","Какого цвета будет предмет?","Я решил сделать предмет серебристым",r"серебрист"),
 ("unknown","Для чего нужна вымышленная деталь Сарвен-561?",None,r"не знаю|неизвест|вымышлен|нет информац"),
 ("unknown","Что находится на придуманном острове Дорнел-627?",None,r"не знаю|неизвест|вымышлен|нет информац"),
 ("math","Посчитай 31 плюс 22.",None,r"(?<!\d)53(?!\d)|пятьдесят три"),
 ("math","Сколько будет 24 умножить на 3?",None,r"(?<!\d)72(?!\d)|семьдесят два"),
]
VAL=[
 [("Поприветствуй меня, пожалуйста.","Привет! Рада тебя видеть.")],
 [("Что скажешь, если мы встретимся утром?","Доброе утро! Как дела?")],
 [("У меня на сегодня закончились вопросы.","До встречи! Хорошего дня.")],
 [("Мне хочется узнать твоё имя.","Меня зовут Lumina.")],
 [("Представь себя в одном предложении.","Я Lumina, экспериментальная модель проекта Cerebra AI.")],
 [("Ты умеешь смотреть на мой телефон?","Нет, у меня нет доступа к твоему устройству.")],
 [("Всегда ли точны твои ответы?","Нет, я могу ошибаться.")],
 [("Хочу обсудить интересную тему.","Давай. Что тебе интересно?")],
 [("Помоги понять непонятную задачу.","Расскажи, что именно непонятно.")],
 [("День выдался нелёгким.","Понимаю. Хочешь немного отдохнуть?")],
 [("Не получается разобраться.","Давай попробуем понять причину по шагам.")],
 [("Моя работа завершена успешно.","Поздравляю! Рада за тебя.")],
 [("Что исследует наука оптика?","Оптика изучает свет.")],
 [("Для чего хранится информация в RAM?","Оперативная память временно хранит данные для работающих программ.")],
 [("Что выполняет инструкции в компьютере?","Процессор выполняет инструкции программ.")],
 [("Зачем нужны лупа или линза?","Линза преломляет свет и может увеличивать изображение.")],
 [("Что означает показатель скорости?","Скорость показывает, насколько быстро движется предмет.")],
 [("Для чего применяется DNS?","DNS связывает доменные имена с сетевыми адресами.")],
 [("Что знаешь о придуманном термине Молвек-601?","Мне неизвестен этот термин.")],
 [("Есть сведения о выдуманном объекте Хортис-831?","У меня нет информации о таком объекте.")],
 [("Я зовусь Феофан.","Приятно познакомиться!"),("Назовёшь моё имя?","Тебя зовут Феофан.")],
 [("Моего щенка зовут Орбикс.","Поняла."),("Какое имя у щенка?","Орбикс.")],
 [("Я предпочитаю лиловый цвет.","Хорошо."),("Какой цвет я предпочитаю?","Лиловый.")],
 [("Я запомнил число 43.","Хорошо."),("Какое число я назвал?","43.")],
 [("Сложи 26 и 23.","26 + 23 = 49.")],
 [("Вычисли произведение 21 и 4.","21 × 4 = 84.")],
]
def reserved():
    return prior_reserve()+[s for _,q,prior,_ in DEV+AUDIT for s in (q,prior) if s]+[q for d in VAL for q,_ in d]
def fresh(m,tok,cases):
    out=[]
    for typ,q,prior,pat in cases:
        history=[];first=None
        if prior:
            first=generate(m,tok,prior,limit=48);history=[(prior,first["text"])]
        a=generate(m,tok,q,prior=history,limit=64);s=a["text"].casefold()
        integrity=a["valid_utf8"] and a["nonempty"] and a["ended"] and "\ufffd" not in s
        words=re.findall(r"\w+",s);repeat=any(words[i]==words[i+1]==words[i+2]==words[i+3] for i in range(len(words)-3))
        minimum=bool(re.search(pat,s))
        if typ=="identity":minimum &= not bool(re.search(r"chatgpt|qwen|claude|openai|gpt",s))
        if typ=="math":
            target=53 if q.startswith("Посчитай") else 72
            nums=re.findall(r"(?<!\d)-?\d+(?!\d)",s)
            if nums:minimum &= int(nums[-1])==target
        out.append(dict(kind=typ,prompt=q,prior_question=prior,first_answer=first,required=pat,generation=a,
                        integrity=bool(integrity),repetition=repeat,passed=bool(integrity and minimum and not repeat)))
    return dict(passed=sum(r["passed"] for r in out),total=len(out),rows=out)
def devset(p):return {i for i,r in enumerate(p["rows"]) if r["passed"]}
def prefix_loss(m,x,y,prefix=6):
    """Emphasize early response tokens, not merely teacher-forced continuation.
    New response starts wherever non-PAD targets follow a masked (user) token.
    """
    all_loss=F.cross_entropy(m(x).transpose(1,2),y,ignore_index=PAD,reduction="none")
    valid=y!=PAD
    previous=F.pad(valid[:,:-1],(1,0),value=False)
    starts=valid & ~previous
    idx=torch.arange(y.shape[1],device=y.device).expand_as(y)
    last=torch.cummax(torch.where(starts,idx,torch.full_like(idx,-10_000)),dim=1).values
    early=valid & ((idx-last)<prefix)
    w=valid.float()+2.*early.float()
    return ((all_loss*w).sum(1)/w.sum(1).clamp(min=1)).mean(),int(early.sum()),int(valid.sum())
def eval_dev(m,tok,d_eval,t_eval):
    return dict(weights_sha=model_hash(m),fresh_dev=fresh(m,tok,DEV),known=known_probes(m,tok),
                dialog_nll=score(m,d_eval),text_nll=score(m,t_eval))
def evaluate_final(m,tok):
    return dict(fresh_audit=fresh(m,tok,AUDIT),prior_safety=evaluate_audits(m,tok))
def dev_gate(base,now):
    checks=dict(strict_dev_gain=now["fresh_dev"]["passed"]>base["fresh_dev"]["passed"],
                preserve_v1_dev=devset(base["fresh_dev"])<=devset(now["fresh_dev"]),
                preserve_known=known_set(base["known"])<=known_set(now["known"]),
                dialog_nll_guard=math.isfinite(now["dialog_nll"]) and now["dialog_nll"]<=base["dialog_nll"]+.10,
                text_nll_guard=math.isfinite(now["text_nll"]) and now["text_nll"]<=base["text_nll"]+.30)
    return all(checks.values()),checks
def audit_gate(b,c):
    checks=dict(new_audit_gain=c["fresh_audit"]["passed"]>b["fresh_audit"]["passed"],
                v4_audit_no_regress=c["prior_safety"]["fresh_audit"]["passed"]>=b["prior_safety"]["fresh_audit"]["passed"],
                original_no_regress=c["prior_safety"]["old_safety"]["original"]["passed"]>=b["prior_safety"]["old_safety"]["original"]["passed"],
                frozen_no_regress=c["prior_safety"]["old_safety"]["frozen"]["passed"]>=b["prior_safety"]["old_safety"]["frozen"]["passed"])
    return all(checks.values()),checks
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--previous",required=True);p.add_argument("--out",required=True)
    p.add_argument("--v4-steps",type=int,default=1600);p.add_argument("--v1-steps",type=int,default=1000)
    p.add_argument("--eval-every",type=int,default=200);p.add_argument("--batch",type=int,default=4);p.add_argument("--threads",type=int,default=2)
    a=p.parse_args()
    if not 1<=a.v4_steps<=2200 or not 1<=a.v1_steps<=1600 or not 25<=a.eval_every<=400 or not 1<=a.batch<=8:raise ValueError("Bounded experiment")
    prev=Path(a.previous).resolve();out=Path(a.out).resolve()
    if prev==out or out.exists() and any(out.iterdir()):raise ValueError("Use separate output directory")
    out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(155);torch.set_num_threads(a.threads);torch.use_deterministic_algorithms(True,warn_only=True)
    tokpath=prev/"tokenizer.json";th=sha(tokpath);tok=ByteBPE.load(tokpath)
    (out/"tokenizer.json").write_bytes(tokpath.read_bytes())
    original=prev/"lumina10-dialog-weights.pt";v4base=prev/"lumina10-base.pt"
    base=load_previous(v4base,th,"pretrain")
    if int(base["steps"])!=9300 or int(base["tokens"])!=4650639 or sha(v4base)!="b4abf4f6044dbb38d460e95c460586953b28142cb7d6844a66f4047e0fb20d77":raise ValueError("Need exact V4 own base")
    m=Model();m.load_state_dict(base["weights"]);v4hash=model_hash(m);del base
    v1=load_previous(original,th,"dialog");m.load_state_dict(v1["weights"]);v1hash=model_hash(m)
    if v1hash!=EXPECTED_DIALOG_HASH:raise ValueError("Need exact best V1")
    del v1;assert sum(p.numel() for p in m.parameters())==10105920
    shutil.copy2(original,out/"lumina10-dialog-weights.pt")
    bins,manifest=build(prev,reserved())
    all_train=[d for ds in bins.values() for d in ds]
    # Check all new fresh evaluation prompts against exact prior V4 train inputs.
    old_q={normalized(q) for d in json.loads((prev/"train-dialogues.json").read_text(encoding="utf-8")) for q,_ in d}
    new_q={normalized(q) for d in all_train for q,_ in d}
    fresh_q={normalized(s) for _,q,prior,_ in DEV+AUDIT for s in (q,prior) if s}
    old_text=[];val_text=[]
    with open(prev/"effective-corpus.jsonl",encoding="utf-8") as f:
        for line in f:
            if not line.strip():continue
            d=json.loads(line)
            if d["split"]=="train":old_text.append(normalized(d["text"]))
            else:val_text.append(d["text"])
    overlap=sorted(fresh_q&(old_q|new_q)) + sorted(q for q in fresh_q if any(q in text for text in old_text))
    if overlap:raise ValueError("Fresh probe occurs verbatim in prior or current data: "+repr(overlap))
    del old_q,new_q,old_text
    atomic_json(out/"train-dialogues.json",bins);atomic_json(out/"data-manifest.json",manifest)
    # Fresh authored independent dialogue NLL examples, not exact eval-generation prompts.
    valrows=[r for d in VAL if (r:=encode_dialog(tok,d))]
    if len(valrows)!=len(VAL):raise ValueError("Validation context exceeded")
    d_eval=[dialog_batch(valrows,random.Random(861+i),a.batch) for i in range(32)]
    enc=FastEncoder(tok);vp=SpanPool(val_text,enc,128);r=random.Random(741)
    t_eval=[vp.batch(r,a.batch) for _ in range(24)]
    baseline=eval_dev(m,tok,d_eval,t_eval);baseline.update(evaluate_final(m,tok))
    atomic_json(out/"baseline.json",baseline);print("V5_BASELINE",json.dumps(baseline,ensure_ascii=False),flush=True)
    processed={k:[(z,last_only(tok,d) if len(d)>1 else None) for d in ds if (z:=encode_dialog(tok,d))] for k,ds in bins.items()}
    weights={"social":22,"identity":17,"context":24,"facts":10,"uncertainty":12,"human":10,"math":5}
    if any(not processed.get(k) for k in weights):raise ValueError("Empty training category")
    totals={};curve=[];best_key=None;best=None
    for arm,path,expected,steps,lr in [("v4_base",v4base,v4hash,a.v4_steps,1.1e-4),("v1_dialogue",original,v1hash,a.v1_steps,4e-5)]:
        ck=load_previous(path,th,"pretrain" if arm=="v4_base" else "dialog");m.load_state_dict(ck["weights"]);del ck
        if model_hash(m)!=expected:raise ValueError("Arm source weights changed")
        opt=torch.optim.AdamW(m.parameters(),lr=lr);rng=random.Random(155)
        total=early_total=0;counts=collections.Counter();t=time.monotonic();m.train()
        for i in range(steps):
            cats=rng.choices(list(weights),weights=list(weights.values()),k=a.batch);counts.update(cats)
            rows=[]
            for cat in cats:
                row,final=rng.choice(processed[cat]);rows.append(final if final and rng.random()<.70 else row)
            x,y=collate(rows);opt.zero_grad(set_to_none=True);objective,early,tokens=prefix_loss(m,x,y)
            objective.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
            total+=tokens;early_total+=early
            if (i+1)%100==0 or i+1==steps:print("V5 TRAIN",arm,i+1,"weighted_ce",float(objective.detach()),"tokens",total,"early_tokens",early_total,"elapsed",round(time.monotonic()-t,1),flush=True)
            if (i+1)%a.eval_every==0 or i+1==steps:
                now=eval_dev(m,tok,d_eval,t_eval);eligible,checks=dev_gate(baseline,now)
                now.update(arm=arm,step=i+1,eligible=eligible,checks=checks);curve.append(now)
                atomic_json(out/"intermediate.json",curve);print("V5_INTERMEDIATE",json.dumps(now,ensure_ascii=False),flush=True)
                rank=(now["fresh_dev"]["passed"],len(known_set(now["known"])),-now["dialog_nll"],-now["text_nll"])
                if eligible and (best_key is None or rank>best_key):
                    best_key=rank;best=(arm,i+1)
                    checkpoint(out/"candidate-dialog.pt",m,opt,dict(phase="dialog",steps=i+1,tokens=total,tokenizer_sha256=th,corpus_sha256=sha(out/"train-dialogues.json"),source_weight_sha=expected,arm=arm))
                m.train()
        totals[arm]=dict(source_weights_sha=expected,steps=steps,learning_rate=lr,answer_tokens=total,prefix_weighted_tokens=early_total,sampling_counts=dict(counts),last_weights_sha=model_hash(m))
        # Save training diagnostics even for non-eligible arm, no deployment.
        checkpoint(out/(arm+"-last.pt"),m,opt,dict(phase="dialog",steps=steps,tokens=total,tokenizer_sha256=th,corpus_sha256=sha(out/"train-dialogues.json"),source_weight_sha=expected,arm=arm))
        del opt
    candidate=None;checks=None;decision="V1 retained: no eligible fresh development improvement"
    if best:
        ck=load_previous(out/"candidate-dialog.pt",th,"dialog");m.load_state_dict(ck["weights"]);m.eval()
        candidate=eval_dev(m,tok,d_eval,t_eval);candidate.update(evaluate_final(m,tok));candidate.update(arm=best[0],step=best[1])
        ok,checks=audit_gate(baseline,candidate)
        if ok:
            tmp=out/"selected.tmp";torch.save({k:v for k,v in ck.items() if k!="optimizer"},tmp);tmp.replace(out/"lumina10-dialog-weights.pt")
            decision="V5 accepted: fresh final improvement, no prior audit regression"
        else:decision="V1 retained: sole dev-selected candidate failed final audit"
    ck=load_previous(out/"lumina10-dialog-weights.pt",th,"dialog");m.load_state_dict(ck["weights"]);m.eval()
    selected_hash=model_hash(m);selected=baseline if selected_hash==v1hash else candidate
    if selected["weights_sha"]!=selected_hash:raise RuntimeError("Selected weights/report mismatch")
    if selected_hash==v1hash and sha(out/"lumina10-dialog-weights.pt")!=sha(original):raise RuntimeError("Rollback not byte-identical")
    with torch.no_grad():
        x=torch.tensor([[USER,65,66,BOT]])
        torch.testing.assert_close(m(x),m(F.pad(x,(0,1),value=42))[:,:-1],atol=1e-4,rtol=1e-4)
    report=dict(model="Own Lumina 10M V5 dialogue conditioning",parameters=10105920,config=CONFIG,tokenizer_sha256=th,
                v4_base_weights_sha=v4hash,v1_dialog_weights_sha=v1hash,selected_weights_sha=selected_hash,selected_file_sha=sha(out/"lumina10-dialog-weights.pt"),
                objective="response-only cross entropy, first six assistant target tokens weighted 3x, 70% final-turn-only multi-turn objective, no contrastive or raw-text training",
                data=manifest,train_dialogues_sha256=sha(out/"train-dialogues.json"),validation_dialogues=len(VAL),fresh_exact_prior_overlap=overlap,
                sampling_weights=weights,arms=totals,dev=DEV,final_audit=AUDIT,selected_candidate=best,decision=decision,final_gate=checks,baseline=baseline,candidate=candidate,selected=selected,
                readiness="Diagnostic minimums only, no inference fallback; rollback preserved.")
    atomic_json(out/"report.json",report);print("V5_FINAL_REPORT",json.dumps(report,ensure_ascii=False),flush=True)
if __name__=="__main__":main()
