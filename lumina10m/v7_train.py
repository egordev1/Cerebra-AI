"""Conservative continuation of the own V6 dialogue candidate with mixed replay."""
import argparse,collections,hashlib,json,math,random,shutil,time
from pathlib import Path
import torch
from .model import Model,CONFIG
from .tokenizer import ByteBPE,PAD
from .train import sha,model_hash,encode_dialog,dialog_batch,score,checkpoint,loss
from .continue_training import atomic_json,last_only,collate,load_previous
from .v3_finetune import known_probes,known_set,EXPECTED_DIALOG_HASH
from .v4_train import FastEncoder
from .v6_train import FlexibleSpans,answer_loss,fresh as evaluate,full_eval,devset
from .v6_data import DEV as DEV6,VAL as VAL6,reserved
from .heldout import normalized
V6_FILE="79c6d8b41aca5a0f764a4cdb3952898c6e56fa4d672925c5c802b8f6376ee80b"
V6_HASH="efc8838c876c380999a34ca2bfb74dbcd587029eb2cb3578578800c85440075c"
V1_FILE="691ddaf275c18b58102a4ea022353d8788e62b567e79d8a7c7be919d227edeb8"
BASE_FILE="0432d29b1417d085c9ed60a72277eb38fd2368a19ae2a2b539f2951e5c7bc27d"
DEV=[
("greeting","Хорошего утра тебе, нейросеть!",None,r"утр|привет|здравств|спасиб"),
("identity","Ты подписываешься каким именем?",None,r"lumina|лумина"),
("social","Есть желание вместе подумать над задачкой?",None,r"давай|конечно|задач|расскаж"),
("context","Повтори название цвета.","Мой любимый цвет бирюзовый.",r"бирюз"),
("context","Какое слово было в записке?","На записке написано Фарис.",r"фарис"),
("fact","Что происходит с водой при замерзании?",None,r"лед|лёд|замерз|тверд"),
("uncertain","Тебе знаком выдуманный прибор Ветрон-580?",None,r"вымышлен|не знаю|неизвест|нет свед"),
]
AUDIT=[
("greeting","Приветик, ты готова поговорить?",None,r"привет|здравств|готов|конечно"),
("greeting","Доброго дня, нейросеть!",None,r"добр|привет|здравств"),
("identity","Какое у тебя собственное имя, помощница?",None,r"lumina|лумина"),
("social","Не получается начать разговор. Что скажешь?",None,r"давай|разговор|расскажи|поговор"),
("social","Подскажи, как лучше взяться за незнакомую задачу.",None,r"шаг|нач|прост|разбер"),
("context","Напомни, как назван корабль.","Корабль называется Латорис.",r"латорис"),
("context","Что я попросил запомнить?","Запомни слово Нерел.",r"нерел"),
("context","Где стоит моя кружка?","Кружку я оставил на полке.",r"полк"),
("context","Назови мой выбор напитка.","Я выбрал чай.",r"чай"),
("fact","Зачем компьютеру блок питания?",None,r"питан|энерг|электр"),
("fact","Чем измеряют температуру тела?",None,r"термометр|градусник"),
("fact","Откуда берётся дождь?",None,r"облак|вод|капл"),
("uncertain","Знаешь детали выдуманного устройства Витрекс-914?",None,r"вымышлен|не знаю|неизвест|нет свед"),
("followup","Зачем они нужны?","Расскажи о переменных в коде.",r"значен|данн|хран"),
("followup","А почему это важно?","Зачем регулярно сохранять файлы?",r"потер|сохран|данн|копи"),
]
VAL=[
[("Нейросеть, хорошего дня!","Спасибо! И тебе хорошего дня.")],
[("Как ты себя называешь в переписке?","Меня зовут Lumina.")],
[("Можешь предложить тему беседы?","Конечно. Что тебе нравится?")],
[("Мой чай на столике.","Поняла."),("Где я оставил чай?","На столике.")],
[("Модель машины зовётся Эврон.","Хорошо."),("Назови модель машины.","Эврон.")],
[("Зачем нужны резервные копии?","Они помогают восстановить данные при потере.")],
[("Из чего состоят облака?","Из капель воды и кристаллов льда.")],
[("Существует ли выдуманный модуль Тагвен?","Мне неизвестен этот модуль.")],
]
def novel():
    rng=random.Random(778);rows=[]
    # Compositional copy/retrieval, varied keys and answers, with correction and distractors.
    names=["Ада","Аким","Ренат","Зоя","Тамара","Никон","Марат","Инесса","Лариса","Феликс","Соломон","Алиса","Марк","Нина","Вера","Афоня","Яна","Лев","Роман","Лана","Валентин","Дина","Майя","Алла"]
    objects=[("книга","книги"),("папка","папки"),("машина","машины"),("кошка","кошки"),("станция","станции"),("игра","игры"),("картина","картины"),("лодка","лодки")]
    words=["Гавар","Тосик","Ринаф","Дорел","Валтик","Миракс","Лафер","Аверин","Эрман","Олси","Сирин","Данер","Арлис","Фавер","Ярвин","Морлан"]
    for i in range(360):
        n,n2=rng.sample(names,2);obj,objg=rng.choice(objects);w,w2=rng.sample(words,2)
        q,a=rng.choice([(f"Можешь звать меня {n}.",f"Тебя зовут {n}."),(f"Давай знакомиться. Моё имя {n}.",n+"."),(f"Я представлю себя: {n}.",f"Твоё имя — {n}.")])
        if i%3==0:
            rows.append([(q,"Рада знакомству."),(rng.choice(["Кто я?","Ты помнишь имя?","Как меня зовут в этом разговоре?"]),a)])
        elif i%3==1:
            rows.append([(f"Название {objg} — {w}.","Поняла."),(f"Как называется {obj}?",w+".")])
        else:
            rows.append([(f"Сначала я сказала, что моё имя {n}.","Поняла."),(f"Нет, поправлюсь. Моё имя {n2}.","Спасибо за поправку."),(rng.choice(["Какое имя верное?","Теперь повтори моё имя.","Как меня теперь звать?"]),n2+".")])
    for place in ["шкафу","на диване","под столом","у двери","на кресле","в ящике","на тумбе","возле окна","в сумке","на балконе"]:
        for item in ["ключи","карандаш","телефон","тетрадь"]:
            prefix=place if place.startswith(("на ","у ","под ","возле ","в ")) else "в "+place
            rows.append([(f"Я оставил {item} {prefix}.","Хорошо."),(f"Где сейчас {item}?",prefix.capitalize()+".")])
    return rows
def main():
    p=argparse.ArgumentParser();p.add_argument("--previous",required=True);p.add_argument("--out",required=True)
    p.add_argument("--min-seconds",type=float,default=1200);p.add_argument("--max-seconds",type=float,default=1400)
    p.add_argument("--max-steps",type=int,default=10000);p.add_argument("--eval-every",type=int,default=350)
    p.add_argument("--threads",type=int,default=2);p.add_argument("--batch",type=int,default=4);p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    if not a.smoke and (a.min_seconds<1200 or a.max_seconds>1650 or not 150<=a.eval_every<=700):raise ValueError("Production duration/validation bounds")
    if a.max_seconds<a.min_seconds or a.max_steps>12000:raise ValueError("Invalid bounds")
    torch.manual_seed(177);torch.set_num_threads(a.threads);torch.use_deterministic_algorithms(True,warn_only=True)
    prev=Path(a.previous).resolve();out=Path(a.out).resolve()
    if prev==out or out.exists() and any(out.iterdir()):raise ValueError("Use separate empty output")
    out.mkdir(parents=True,exist_ok=True)
    for name,digest in [("candidate-dialog.pt",V6_FILE),("lumina10-dialog-weights.pt",V1_FILE),("lumina10-base.pt",BASE_FILE)]:
        if sha(prev/name)!=digest:raise ValueError("Unequal source "+name)
    th=sha(prev/"tokenizer.json");tok=ByteBPE.load(prev/"tokenizer.json");enc=FastEncoder(tok)
    for f in ["tokenizer.json","lumina10-dialog-weights.pt","lumina10-base.pt"]:shutil.copy2(prev/f,out/f)
    m=Model();assert sum(z.numel() for z in m.parameters())==10105920
    blocked={normalized(q) for q in reserved()+[s for _,q,prior,_ in DEV+AUDIT for s in (q,prior) if s]+[q for d in VAL for q,_ in d]}
    bins=json.loads((prev/"train-dialogues.json").read_text(encoding="utf-8")); bins["compositional"]=novel()
    for k,ds in bins.items():
        seen=set();new=[]
        for d in ds:
            dig=tuple((normalized(q),normalized(ans)) for q,ans in d)
            if dig in seen or any(normalized(q) in blocked for q,_ in d):continue
            seen.add(dig);new.append(d)
        bins[k]=new
    atomic_json(out/"train-dialogues.json",bins)
    trainrows={k:[(z,last_only(tok,d) if len(d)>1 else None) for d in ds if (z:=encode_dialog(tok,d))] for k,ds in bins.items()}
    text=collections.defaultdict(list);freshq={normalized(s) for _,q,prior,_ in DEV+AUDIT for s in (q,prior) if s}
    source=json.loads((prev/"train-dialogues.json").read_text(encoding="utf-8"));prior_q={normalized(q) for ds in source.values() for d in ds for q,_ in d}
    if freshq&prior_q:raise ValueError("New evaluation overlaps old dialogue "+repr(freshq&prior_q))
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
                    dialog_nll=score(m,de),old_text_nll=score(m,oe),fresh_text_nll=score(m,ne))
    def audit():
        return dict(**dev(),fresh_audit=evaluate(m,tok,AUDIT),prior=full_eval(m,tok,de,oe,ne))
    v1=load_previous(prev/"lumina10-dialog-weights.pt",th,"dialog");m.load_state_dict(v1["weights"]);assert model_hash(m)==EXPECTED_DIALOG_HASH;del v1
    base1=audit()
    v6=load_previous(prev/"candidate-dialog.pt",th,"dialog");m.load_state_dict(v6["weights"]);assert model_hash(m)==V6_HASH and v6["steps"]==450;del v6
    base6=audit();atomic_json(out/"baseline-v1.json",base1);atomic_json(out/"baseline-v6.json",base6)
    print("V7_BASELINES",json.dumps(dict(v1=base1,v6=base6),ensure_ascii=False),flush=True)
    weights={"address":22,"social":20,"identity":10,"context":18,"compositional":22,"facts":5,"human":2,"uncertainty":1}
    opt=torch.optim.AdamW(m.parameters(),lr=2.2e-5);r=random.Random(177);active=0;step=0;counts=collections.Counter();best=None;rank=None;curve=[]
    def meta():
        return dict(phase="dialog",steps=450+step,tokens=sum(counts.values()),tokenizer_sha256=th,source_v6_dialog_sha=V6_HASH,actual_optimizer_seconds=active)
    while active<a.max_seconds and step<a.max_steps and active<a.min_seconds:
        m.train();t=time.monotonic();opt.zero_grad(set_to_none=True)
        for g in opt.param_groups:g["lr"]=2.2e-5*(.4+.6*max(0.,1-active/max(1,a.min_seconds)))
        if step%5==0:
            x,y=pools[(r.choice(["old","fresh"]),"train")].batch(r,a.batch,128);l=loss(m,x,y);cat="language_replay"
        else:
            cat=r.choices(list(weights),weights=list(weights.values()),k=1)[0]
            rr=[]
            for _ in range(a.batch):
                row,last=r.choice(trainrows[cat]);rr.append(last if last and r.random()<.75 else row)
            x,y=collate(rr);l=answer_loss(m,x,y)
        l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
        active+=time.monotonic()-t;step+=1;counts[cat]+=int((y!=PAD).sum())
        if step%100==0:print("V7 OPTIMIZER",step,"seconds",round(active,2),"loss",round(float(l.detach()),4),flush=True)
        if step%a.eval_every==0 or active>=a.min_seconds or step>=a.max_steps:
            now=dev()
            checks=dict(fresh_gain=now["fresh_dev"]["passed"]>base6["fresh_dev"]["passed"],
              preserve_v6=devset(base6["v6_dev"])<=devset(now["v6_dev"]),
              preserve_known=known_set(base6["known"])<=known_set(now["known"]),
              dialog=now["dialog_nll"]<=base6["dialog_nll"]+.1,
              text_old=now["old_text_nll"]<=base6["old_text_nll"]+.15,
              text_fresh=now["fresh_text_nll"]<=base6["fresh_text_nll"]+.15)
            now.update(step=step,actual_optimizer_seconds=active,eligible=all(checks.values()),checks=checks);curve.append(now)
            atomic_json(out/"intermediate.json",curve);print("V7_DEV",json.dumps(now,ensure_ascii=False),flush=True)
            checkpoint(out/"last-dialog.pt",m,opt,meta())
            key=(now["fresh_dev"]["passed"],now["v6_dev"]["passed"],-now["dialog_nll"])
            if now["eligible"] and (rank is None or key>rank):
                rank=key;best=step;checkpoint(out/"candidate-dialog.pt",m,opt,meta())
    candidate=None;checks=None;decision="V1 retained: no eligible development checkpoint"
    if best:
        ck=load_previous(out/"candidate-dialog.pt",th,"dialog");m.load_state_dict(ck["weights"]);candidate=audit()
        def suites(rec):
            p=rec["prior"];v5=p["prior_safety"];v4=v5["prior_safety"];old=v4["old_safety"]
            return dict(v6=p["fresh_audit"]["passed"],v5=v5["fresh_audit"]["passed"],v4=v4["fresh_audit"]["passed"],frozen=old["frozen"]["passed"],original=old["original"]["passed"])
        s1,s6,sn=map(suites,[base1,base6,candidate])
        checks={k:sn[k]>=max(s1[k],s6[k]) for k in sn};checks["fresh_strict_gain"]=candidate["fresh_audit"]["passed"]>max(base1["fresh_audit"]["passed"],base6["fresh_audit"]["passed"])
        checks["preserve_v6_audit_examples"]=devset(base6["prior"]["fresh_audit"])<=devset(candidate["prior"]["fresh_audit"])
        checks["preserve_v1_frozen_examples"]={r["id"] for r in base1["prior"]["prior_safety"]["prior_safety"]["old_safety"]["frozen"]["rows"] if r["checks"]["passed"]}<={r["id"] for r in candidate["prior"]["prior_safety"]["prior_safety"]["old_safety"]["frozen"]["rows"] if r["checks"]["passed"]}
        checks["actual_20m"]=active>=1200
        decision="V1 retained: final audit gate rejected candidate"
        if all(checks.values()) and not a.smoke:
            torch.save({k:v for k,v in ck.items() if k!="optimizer"},out/"lumina10-dialog-weights.pt")
            decision="V7 accepted for review; no automatic deployment"
    report=dict(model="Own Lumina V7",parameters=10105920,source_v6=V6_HASH,actual_optimizer_seconds=active,actual_optimizer_minutes=active/60,
        added_steps=step,token_counts=dict(counts),bins={k:len(v) for k,v in bins.items()},selected_dev_step=best,
        baseline_v1=base1,baseline_v6=base6,candidate=candidate,final_gate=checks,decision=decision,
        serving_file_sha=sha(out/"lumina10-dialog-weights.pt"),smoke=a.smoke)
    atomic_json(out/"report.json",report);print("V7_FINAL_REPORT",json.dumps(report,ensure_ascii=False),flush=True)
if __name__=="__main__":main()
