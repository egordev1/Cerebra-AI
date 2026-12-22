"""Additional verified public Russian human dialogues. No private conversations or model weights."""
import gzip, json, hashlib, re
from pathlib import Path
from lumina.human_dialogs import ok, safe_topic

REV="179dd21fc55192153d94adb0e0ce8f69e222bf75"
FILE="2023-11-05_oasst2_ready.messages.jsonl.gz"
URL=f"https://huggingface.co/datasets/OpenAssistant/oasst2/resolve/{REV}/{FILE}"
SHA="a9f240c4c77aa1378364f70d37e753c07ba284e247b019d700e1947a0e5da751"
SIZE=54301900
SOCIAL=re.compile(r"\b(привет\w*|здравств\w*|спасибо|настроени\w*|разговор\w*|поговор\w*|общат\w*|добрый|доброе|доброго|помог\w*|интерес\w*|совет\w*|объясн\w*|расскаж\w*|почему|что такое|как дела|пожалуйста|вопрос\w*|ответ\w*|познаком\w*|кухн\w*|готов\w*|рецепт\w*|путешеств\w*|город\w*|спорт\w*|упражнен\w*|фотограф\w*|дизайн\w*|цвет\w*|материал\w*|домашн\w*|привычк\w*|работ\w*|объясни|назови|помоги|приведи|сравни|составь|план\w*|словар\w*|истори\w*|культур\w*|сказк\w*|организац\w*|задач\w*)\b",re.I)
DENY=re.compile(r"\b(депресси\w*|лекарств\w*|диагноз\w*|болезн\w*|лечени\w*|медицин\w*|инвестиц\w*|кредит\w*|акци[яий]|порно\w*|эротик\w*|религи\w*|политик\w*|убий\w*|умер\w*|смерт\w*|теракт\w*|военн\w*|оруж\w*|вредонос\w*|взрыв\w*|игнорируй|украин\w*|российск\w* войн\w*|паспорт\w*|парол\w*|секрет\w*|фишинг\w*|openassistant|chatgpt|openai|open assistant|gpt-\d|deepseek|qwen|claude)\b",re.I)
CYR=re.compile(r"[а-яё]",re.I)
LETTERS=re.compile(r"[а-яёa-z]",re.I)
def normalized(s):return " ".join(s.casefold().replace("ё","е").split()).rstrip("?!.,")
def strict_ok(x):
    if not ok(x) or x.get("tree_state")!="ready_for_export":return False
    s=x.get("text","").strip()
    if DENY.search(s) or re.search(r"system prompt|ignore previous|https?://|\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",s,re.I):return False
    # require human review, and reject task failures and low-rated replies
    labels=x.get("labels") or {}
    if (labels.get("fails_task") or {}).get("value",0)>0:return False
    if x.get("role")=="assistant":
        q=labels.get("quality") or {}
        if q.get("count",0)>0 and q.get("value",0)<.5:return False
    return bool(LETTERS.search(s)) and len(CYR.findall(s))/max(1,len(LETTERS.findall(s)))>=.55
def pair(q,a):
    if not strict_ok(q) or not strict_ok(a):return None
    if q.get("role")!="prompter" or a.get("role")!="assistant" or a.get("rank") not in (0,1):return None
    s,t=q["text"].strip(),a["text"].strip()
    if not 3<=len(s.encode())<=420:return None
    if len(t.encode())>900:
        parts=re.split(r"(?<=[.!?])\s+",t);short=""
        for sent in parts:
            candidate=(short+" "+sent).strip()
            if len(candidate.encode())>900:break
            short=candidate
        t=short
    if not 8<=len(t.encode())<=900:return None
    if not (safe_topic.search(s+" "+t) or SOCIAL.search(s)):return None
    return (s,t)
def additional_human(path,previous_manifest,output_manifest):
    src=Path(path)
    if src.stat().st_size!=SIZE:raise ValueError("OASST2 size mismatch")
    with src.open("rb") as f:actual=hashlib.file_digest(f,"sha256").hexdigest()
    if actual!=SHA:raise ValueError("OASST2 checksum mismatch")
    prev=json.loads(Path(previous_manifest).read_text(encoding="utf-8"))
    seen_tree={str(r["tree"]) for r in prev["records"]}
    rows={}
    with gzip.open(src,"rt",encoding="utf-8") as f:
        for line in f:
            x=json.loads(line)
            if x.get("lang")=="ru" and x.get("message_tree_id") not in seen_tree:
                rows[x["message_id"]]=x
    train=[];val=[];records=[];seen=set()
    # Highest-ranked response per normalized prompt within each tree. Keep most factual
    # replies short enough for context and include safe coherent prior turns when present.
    assistants=sorted((x for x in rows.values() if x["role"]=="assistant" and x.get("rank") in (0,1)),key=lambda x:(x.get("rank"),x["message_id"]))
    for a in assistants:
        q=rows.get(a.get("parent_id"))
        if not q:continue
        row=pair(q,a)
        if not row:continue
        tree=a["message_tree_id"]
        key=(tree, normalized(row[0]))
        if key in seen:continue
        chain=[row];ids=[(q["message_id"],a["message_id"])]
        prior=rows.get(q.get("parent_id"))
        if prior and prior.get("role")=="assistant":
            pq=rows.get(prior.get("parent_id"))
            if pq and pq.get("message_tree_id")==tree:
                first=pair(pq,prior)
                if first and sum(len(s.encode())+len(t.encode()) for s,t in [first,row])<=1250:
                    chain.insert(0,first);ids.insert(0,(pq["message_id"],prior["message_id"]))
        sig=hashlib.sha256(json.dumps([[normalized(s),normalized(t)] for s,t in chain],ensure_ascii=False).encode()).hexdigest()
        if sig in seen:continue
        seen.update((sig,key))
        split="validation" if int(hashlib.sha256(tree.encode()).hexdigest()[:8],16)%10==0 else "train"
        (val if split=="validation" else train).append(chain)
        records.append(dict(tree=tree,turns=[dict(question_id=qid,answer_id=aid) for qid,aid in ids],split=split))
    if not train or not val:raise ValueError("Additional dialogue split empty")
    Path(output_manifest).write_text(json.dumps(dict(source=URL,revision=REV,sha256=SHA,license="Apache-2.0",human_annotated=True,previous_trees_excluded=len(seen_tree),records=records),ensure_ascii=False),encoding="utf-8")
    print("OASST2 additional train",len(train),"validation",len(val),"multi-turn",sum(len(d)>1 for d in train+val),flush=True)
    return train,val
