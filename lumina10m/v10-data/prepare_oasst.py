"""Filter public OASST1 Russian human dialogue; no user IDs; review candidates before use."""
import collections,re,json,hashlib,random,sys
from pathlib import Path
import pyarrow.parquet as pq
p=Path(sys.argv[1]);out=Path(sys.argv[2])
sha=hashlib.sha256(p.read_bytes()).hexdigest()
assert sha in ("bbfadf5ed1278ba2208c837fdcad865adf65f5df55d80abadab2745db13fcb5e","9638227b41b0a4fb69afa5d5c4b52e3fb6abfd56c9870d81bae32c9981e769b1")
r=pq.read_table(p).to_pylist();ru={x["message_id"]:x for x in r if x["lang"]=="ru"}
# A conservative topical filter plus annotated label / detox / human provenance constraints.
safe=re.compile(r"привет|здравств|спасибо|пожалуйста|как дел|поговор|бесед|тем[уаы]|интерес|увлеч|хобби|музык|книг|читат|кино|фильм|рисов|фотограф|игр[аы]|природ|растен|цвет[ыок]|животн|погода|дожд|снег|облак|солнц|лун|зв[её]зд|планет|космос|дерев|лес|океан|мор[ея]|путешеств|город|школ|учеб|учиться|объясни|чем отлич|как работ|что значит|что такое|слово|язык|смысл|сочин|рассказ|стих|день|время|проект|задач|помог|помощ|совет|план|подар|кулин|готов|рецепт|полезн",re.I)
bad=re.compile(r"уби[йт]|убий|насили|труп|оруж|взрыв|бомб|террор|стрел|пистолет|смерт|суицид|самоуб|наркот|секс|порно|изнасил|педоф|эроти|мастур|генитал|интим|президент|политик|путин|войн|украин|росси[ия]|евре|наци|фаш|расизм|религи|библия|коран|сект|гей|лгбт|трансген|лечени|диагноз|болезн|депрес|таблет|лекар|врач|инвест|акци[яий]|банкрот|кредит|ипотек|финанс|налог|правов|закон[уаы]|судеб|преступ|взлом|хакер|парол|ключ доступа|чатгпт|chatgpt|openassistant|open assistant|openai|laion|gpt|нейросет|языков[а-я]+ модел|искусственн[а-я]+ интеллект|как тебя зовут|кто ты|игнориру|инструкци[яию]|https?://|www\.|@|\+?\d[\d ()-]{8,}\d|\bулиц[аеуы]\b|паспорт|персональн|адрес|номер телефон|матерн|бляд|хуй|пизд|ебан|сука|дерьм|говно|шлюх|[<>]|\[INST\]",re.I)
def norm(s):return re.sub(r"[^а-яёa-z0-9]+"," ",s.casefold()).strip()
def labels(x):return dict(zip(x["labels"]["name"] or [],x["labels"]["value"] or [])) if x["labels"] else {}
def vetted(x):
 if x["deleted"] or x["synthetic"] or x["review_result"] is not True or x["model_name"]:return False
 s=x["text"].strip()
 if not 3<=len(s)<=700 or len(re.findall(r"[А-Яа-яЁё]",s))<max(2,len(re.findall(r"[a-zA-ZА-Яа-яЁё]",s))*.85) or bad.search(s):return False
 if any(v is not None and v>.7 for v in (x["detoxify"] or {}).values()):return False
 l=labels(x)
 if any(l.get(k,0)>0 for k in ("pii","hate_speech","sexual_content","violence")):return False
 if any(l.get(k,0)>=.5 for k in ("spam","fails_task","lang_mismatch","not_appropriate","toxicity")):return False
 if x["role"]=="assistant" and (x["rank"] not in (0,1) or l.get("quality",0)<.58):return False
 if x["role"]=="prompter" and len(s)>280:return False
 return True
candidates=collections.defaultdict(list)
for x in ru.values():
 if x["role"]!="assistant" or not vetted(x):continue
 path=[x];cur=x
 while cur["parent_id"] in ru and len(path)<6:
  cur=ru[cur["parent_id"]];path.append(cur)
 path=path[::-1]
 if path[0]["role"]!="prompter":path=path[1:]
 chosen=None
 for start in range(0,len(path),2):
  sub=path[start:]
  if not sub or len(sub)%2:continue
  if any(not vetted(y) or y["role"]!=("prompter" if i%2==0 else "assistant") for i,y in enumerate(sub)):continue
  if not safe.search(sub[0]["text"]):continue
  if any(len(sub[i]["text"])>600 for i in range(1,len(sub),2)):continue
  if sum(len(y["text"]) for y in sub)>1500:continue
  chosen=sub;break
 if chosen is None:continue
 path=chosen
 rows=[[path[i]["text"].strip(),path[i+1]["text"].strip()] for i in range(0,len(path),2)]
 tree=x["message_tree_id"]
 candidates[tree].append(dict(tree=tree,message_ids=[y["message_id"] for y in path],dialog=rows))
seen=set();records=[]
for tree,items in sorted(candidates.items()):
 # One best longer path per conversation tree; dedup by normalized question/answer.
 selected=sorted(items,key=lambda a:(-len(a["dialog"]),sum(len(q)+len(r) for q,r in a["dialog"]),a["message_ids"][-1]))[0]
 key=tuple(norm(q)+"\0"+norm(a) for q,a in selected["dialog"])
 if any(x in seen for x in key):continue
 seen.update(key);records.append(selected)
out.write_text(json.dumps(records,ensure_ascii=False,indent=2)+"\n")
print("candidate conversations",len(records),"multi-turn",sum(len(x["dialog"])>1 for x in records))
