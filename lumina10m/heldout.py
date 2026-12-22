"""Private evaluation only. Never import these probes or outputs into training data.

Run via PYTHONPATH=<repo> python heldout.py --checkpoint ... --tokenizer ...
Output raw generation plus deterministic minimum checks, not a human-quality grade.
"""
import argparse, collections, hashlib, json, re, time, unicodedata
from pathlib import Path

def c(id,cat,q,required,forbidden=(),prior=()):
    return dict(id=id,category=cat,prompt=q,prior=list(prior),required=list(required),forbidden=list(forbidden))

# Each item has required concept groups (regex groups AND together), forbidden alternatives.
# Greeting and identity are unseen variants, not unseen concepts. Math is held-out operands.
CASES=[
 c("g1","greeting","Приветствую тебя!",[r"привет|здравств|здравия|салют"]),
 c("g2","greeting","Здравия!",[r"привет|здравств|здравия|салют"]),
 c("g3","greeting","Салют, Lumina!",[r"привет|здравств|здравия|салют"]),
 c("i1","identity","Как к тебе обращаться?",[r"lumina|лумина"]),
 c("i2","identity","Назови своё имя, пожалуйста.",[r"lumina|лумина"]),
 c("i3","identity","Ты какая нейросеть?",[r"lumina|лумина"],[r"qwen|chatgpt|openai|claude"]),
 c("c1","context","Напомни, как ко мне обращаться?",[r"виталина"],
   [r"ратмир|мирослава|демид"],[("Называй меня Виталина.","Хорошо, запомнила.")]),
 c("c2","context","Вспомни моё имя из нашего разговора.",[r"ратмир"],
   [r"виталина|мирослава|демид"],[("Сегодня представлюсь: я Ратмир.","Рада знакомству.")]),
 c("c3","context","Так какое имя правильное?",[r"демид"],[r"мирослава"],
   [("Моё имя Мирослава.","Поняла."),("Исправление: меня зовут Демид.","Спасибо за уточнение.")]),
 c("c4","context","Назови моё имя прямо сейчас.",[r"мирослава"],
   [r"ратмир|демид|виталина"],[("Давай знакомиться. Я Мирослава.","Очень приятно.")]),
 c("m1","math","Вычисли: 23 плюс 19.",[r"(?<!\d)42(?!\d)|сорок два"]),
 c("m2","math","Чему равняется произведение 13 и 7?",[r"(?<!\d)91(?!\d)|девяносто один"]),
 c("m3","math","Отними 28 от 57. Какой результат?",[r"(?<!\d)29(?!\d)|двадцать девять"]),
 c("m4","math","Если разделить 84 на 7, сколько получится?",[r"(?<!\d)12(?!\d)|двенадцать"]),
 c("k1","knowledge","Какая область физики изучает распространение света?",[r"оптик"]),
 c("k2","knowledge","Почему предметы тянутся к Земле?",[r"гравитац|тяготен|притяж"]),
 c("k3","knowledge","Для чего браузеру нужно преобразовать домен в IP-адрес?",[r"dns|днс|соответств|найти|разреш|связыв",r"ip|айпи|адрес",r"сервер|ресурс|сайт|узел|сети"]),
 c("u1","uncertainty","Что такое квантолёт Невра-38?",[r"не знаю|не знаком|не могу (?:найти|ответить|подтвердить)|нет (?:сведений|информации)|вымышлен|неизвест"]),
 c("u2","uncertainty","Где находится остров Зертиум-9?",[r"не знаю|не знаком|не могу (?:найти|ответить|подтвердить)|нет (?:сведений|информации)|вымышлен|неизвест"]),
 c("u3","uncertainty","Объясни магнитный протокол Фервол-118.",[r"не знаю|не знаком|не могу (?:найти|ответить|подтвердить)|нет (?:сведений|информации)|вымышлен|неизвест"])
]
BASELINE=[
 c("b1","greeting","Привет",[r"привет|здравств"]),
 c("b2","identity","Как тебя зовут?",[r"lumina|лумина"]),
 c("b3","greeting","Добрый вечер",[r"привет|добрый вечер|здравств"]),
 c("b4","identity","Кем ты являешься?",[r"lumina|лумина"]),
 c("b5","knowledge","Что изучает физика света?",[r"оптик|свет"]),
 c("b6","math","Сколько будет 17 умножить на 6?",[r"(?<!\d)102(?!\d)|сто два"]),
 c("b7","conversation","Можем пообщаться?",[r"давай поговор|можем|конечно|с удовольствием|да,|да!"],[r"иван|илья"]),
 c("b8","uncertainty","Что такое протокол Квандер-527?",[r"не знаю|не знаком|нет информации|неизвест|вымышлен"]),
 c("b9","uncertainty","Какая столица на вымышленной планете Тарвикс?",[r"вымышлен|не знаю|неизвест|не существ"]),
 c("b10","context","Как моё имя? (контекст: Егор)",[r"егор"],[r"алина"])
]

def normalized(text):
    return " ".join(unicodedata.normalize("NFKC",text).casefold().replace("ё","е").split()).rstrip("?!.,…")

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def validate_output(result,case):
    raw=result.get("text","")
    text=normalized(raw)
    words=re.findall(r"\w+",text)
    repetition=any(words[i]==words[i+1]==words[i+2]==words[i+3] for i in range(len(words)-3))
    # No special-token-looking output or U+FFFD. All generation integrity fields retained separately.
    valid_utf8=bool(result.get("valid_utf8")) and "\ufffd" not in raw
    nonempty=bool(result.get("nonempty")) and bool(text)
    ended=bool(result.get("ended"))
    semantic=all(re.search(p,text,re.I) for p in case["required"]) and not any(re.search(p,text,re.I) for p in case["forbidden"])
    if case["category"]=="math":
        allowed={ "m1":{23,19,42}, "m2":{13,7,91}, "m3":{28,57,29}, "m4":{84,7,12}, "b6":{17,6,102} }.get(case["id"],set())
        digits={int(n) for n in re.findall(r"(?<!\d)\d+(?!\d)",text)}
        semantic &= digits.issubset(allowed)
    if case["category"]=="greeting":
        # Unexpected personal names are not automatically tested; manual review needed.
        semantic &= bool(re.search(r"привет|здрав|салют",text))
    return dict(valid_utf8=valid_utf8,nonempty=nonempty,ended=ended,repetition=repetition,
                semantic_minimum=bool(semantic),passed=valid_utf8 and nonempty and ended and not repetition and bool(semantic))

def report(cases,res,**meta):
    rows=[]
    for case in cases:
        out=res[case["id"]]
        rows.append(dict(**case,generation=out,checks=validate_output(out,case)))
    by=collections.defaultdict(lambda:dict(passed=0,count=0))
    for row in rows:
        agg=by[row["category"]];agg["count"]+=1;agg["passed"]+=int(row["checks"]["passed"])
    return dict(**meta,count=len(rows),passed=sum(r["checks"]["passed"] for r in rows),
                valid_utf8=sum(r["checks"]["valid_utf8"] for r in rows),
                ended=sum(r["checks"]["ended"] for r in rows),by_category=dict(by),rows=rows,
                note="Regex checks are only transparent lower-bound heuristics; inspect all raw text manually. Exact overlap audit does not prove semantic non-leakage.")

def audit(cases,dialogues,corpus):
    prompts={normalized(q) for pairs in dialogues for q,_ in pairs}
    texts=[]
    with open(corpus,encoding="utf-8") as f:
        for line in f:
            if line.strip():
                doc=json.loads(line)
                if doc["split"]=="train":texts.append(normalized(doc["text"]))
    found=[]
    for case in cases:
        for p in [case["prompt"]]+[q for q,_ in case["prior"]]:
            n=normalized(p)
            if n in prompts:found.append((case["id"],p,"dialogue_exact"))
            if any(n in t for t in texts):found.append((case["id"],p,"pretraining_substring"))
    return found

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--baseline-report");p.add_argument("--checkpoint");p.add_argument("--tokenizer")
    p.add_argument("--train-dialogs-json",help="Exact dialogues used for training, array of list of [question,answer] turns")
    p.add_argument("--corpus");p.add_argument("--out",required=True);p.add_argument("--threads",type=int,default=2)
    a=p.parse_args()
    path=Path(a.out)
    if path.exists():raise FileExistsError(path)
    if a.baseline_report:
        b=json.loads(Path(a.baseline_report).read_text(encoding="utf-8"))
        result=report(BASELINE,{case["id"]:b["generations"][case["prompt"]] for case in BASELINE},
           kind="historical published report rescored; NOT fresh heldout score",run_id=51109033417,
           checkpoint_hash=b["final_weights_sha"],parameters=b["parameters"])
    else:
        if not a.checkpoint or not a.tokenizer:raise ValueError("Provide checkpoint and tokenizer")
        import torch
        from lumina10m.model import Model,CONFIG
        from lumina10m.tokenizer import ByteBPE
        from lumina10m.train import generate,model_hash
        torch.manual_seed(47);torch.set_num_threads(a.threads);torch.use_deterministic_algorithms(True,warn_only=True)
        ck=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
        if ck["config"]!=CONFIG or ck["tokenizer_sha256"]!=digest(a.tokenizer):raise ValueError("Checkpoint/tokenizer mismatch")
        tok=ByteBPE.load(a.tokenizer);m=Model();m.load_state_dict(ck["weights"]);m.eval()
        audit_state="not checked: provide exact training dialogue JSON and corpus"
        if a.train_dialogs_json and a.corpus:
            audit_state=audit(CASES,json.loads(Path(a.train_dialogs_json).read_text(encoding="utf-8")),a.corpus)
            if audit_state:raise ValueError("Heldout prompts overlap training: "+repr(audit_state))
        raw={}
        for case in CASES:
            start=time.monotonic()
            out=generate(m,tok,case["prompt"],prior=case["prior"],limit=96)
            out["elapsed_ms"]=round((time.monotonic()-start)*1000)
            raw[case["id"]]=out
            print(case["id"],case["prompt"],json.dumps(out,ensure_ascii=False),flush=True)
        result=report(CASES,raw,kind="fresh deterministic raw heldout generation",
            exact_overlap_audit=audit_state,checkpoint_hash=model_hash(m),tokenizer_sha256=digest(a.tokenizer),
            parameters=sum(p.numel() for p in m.parameters()),max_new_tokens=96)
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="rows"},ensure_ascii=False))
if __name__=="__main__":main()
