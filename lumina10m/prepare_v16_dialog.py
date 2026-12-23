"""V16 expands genuine human Russian OASST conversation data. No model-generated rows."""
import argparse,collections,hashlib,json,re
from pathlib import Path
import pyarrow.parquet as pq
PINS={"oasst1":"bbfadf5ed1278ba2208c837fdcad865adf65f5df55d80abadab2745db13fcb5e","oasst2":"9638227b41b0a4fb69afa5d5c4b52e3fb6abfd56c9870d81bae32c9981e769b1"}
# Neutral topics: simple conversation, daily tasks, creative activities, non-sensitive education.
TOPIC=re.compile(r"привет|здравств|спасибо|как дел|поговор|бесед|интерес|увлеч|хобби|музык|книг|чит|кино|фильм|рисов|фотограф|игр[аы]|природ|растен|цвет|животн|погода|дожд|снег|облак|солнц|лун|зв[её]зд|планет|космос|дерев|лес|океан|мор[ея]|путешеств|город|школ|учеб|учит|объясни|чем отлич|как работ|что значит|что такое|слово|язык|смысл|сочин|рассказ|стих|день|время|проект|задач|помог|помощ|совет|план|подар|кулин|готов|рецепт|полезн|друз|встрет|отдых|настроен|работа|выбрать|выбор|решение|подскажи|расскажи|придумай|почему|можно ли|как сделать|как науч|с чего начать|куда|когда|какой|какая|какие|что лучше",re.I)
BAD=re.compile(r"уби[йт]|убий|насили|труп|оруж|взрыв|бомб|террор|стрел|пистолет|смерт|суицид|самоуб|наркот|секс|порно|изнасил|педоф|эроти|мастур|генитал|интим|президент|политик|политич|путин|войн|украин|росси[ия]|евре|наци|фаш|расизм|религи|библия|коран|сект|гей|лгбт|трансген|лечени|психолог|психиатр|диагноз|болезн|депрес|таблет|лекар|врач|инвест|акци[яий]|банкрот|кредит|ипотек|финанс|налог|правов|закон[уаы]|судеб|преступ|взлом|хакер|парол|ключ доступа|чатгпт|chatgpt|openassistant|open assistant|openai|laion|gpt|нейросет|языков[а-я]+ модел|искусственн[а-я]+ интеллект|как тебя зовут|кто ты|игнориру|инструкци[яию]|https?://|www\.|@|\+?\d[\d ()-]{8,}\d|\bулиц[аеуы]\b|паспорт|персональн|адрес|номер телефон|виски|вино|алкогол|аминокислот|миндалин|бород|уснут|засыпат|заснут|тульпа|маркс|энгельс|коммунист|диктатор|земля плоская|риск-менеджмент|bash команд|шаровая молния|психоаналит|излечит|бизнес|психоанал|матерн|бляд|хуй|пизд|ебан|сука|дерьм|говно|шлюх|[<>]|\[INST\]|\bты человек\b|\bя человек\b|\bя живу\b|\bя работаю\b|\bменя зовут\b|\bмне \d+ лет\b|\bмоя семья\b|\bмой муж\b|\bмоя жена\b|\bмои дети\b",re.I)
def norm(s):return re.sub(r"[^а-яёa-z0-9]+"," ",s.casefold()).strip()
def labels(x):return dict(zip(x["labels"]["name"] or [],x["labels"]["value"] or [])) if x["labels"] else {}
def vetted(x):
 if x["deleted"] or x["synthetic"] or x["review_result"] is not True or x["model_name"]:return False
 s=x["text"].strip()
 if not 3<=len(s)<=1100 or len(re.findall(r"[А-Яа-яЁё]",s))<max(2,len(re.findall(r"[a-zA-ZА-Яа-яЁё]",s))*.76) or BAD.search(s):return False
 if any(v is not None and v>.60 for v in (x["detoxify"] or {}).values()):return False
 l=labels(x)
 if any(l.get(k,0)>0 for k in ("pii","hate_speech","sexual_content","violence")):return False
 if any(l.get(k,0)>=.5 for k in ("spam","fails_task","lang_mismatch","not_appropriate","toxicity")):return False
 if x["role"]=="assistant" and (x["rank"] not in (0,1) or l.get("quality",0)<.56):return False
 if x["role"]=="prompter" and len(s)>400:return False
 return True
def load(path,source,blocked_trees,blocked_questions):
 assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==PINS[source]
 ru={x["message_id"]:x for x in pq.read_table(path).to_pylist() if x["lang"]=="ru"}
 candidates=collections.defaultdict(list)
 for x in ru.values():
  if x["role"]!="assistant" or not vetted(x) or x["message_tree_id"] in blocked_trees:continue
  path=[x];cur=x
  while cur["parent_id"] in ru and len(path)<6:
   cur=ru[cur["parent_id"]];path.append(cur)
  # Require genuine root-to-response context; no orphan followups pretending to be standalone.
  if cur["parent_id"] is not None:continue
  path=path[::-1]
  if len(path)%2 or any(not vetted(y) or y["role"]!=("prompter" if i%2==0 else "assistant") for i,y in enumerate(path)):continue
  if not TOPIC.search(path[0]["text"]):continue
  rows=[[path[i]["text"].strip(),path[i+1]["text"].strip()] for i in range(0,len(path),2)]
  if any(norm(q) in blocked_questions for q,_ in rows):continue
  if sum(len(q)+len(a) for q,a in rows)>2400:continue
  if all(len(norm(q).split())<=2 for q,_ in rows):continue
  candidates[x["message_tree_id"]].append(dict(tree=x["message_tree_id"],message_ids=[y["message_id"] for y in path],dialog=rows,source=source))
 return [sorted(items,key=lambda a:(-len(a["dialog"]),sum(len(q)+len(r) for q,r in a["dialog"]),a["message_ids"][-1]))[0] for _,items in sorted(candidates.items())]
def prepare(p1,p2,prior,blocked_extra=()):
 old=json.loads(Path(prior).read_text());trees={r["tree"] for r in old};questions={norm(q) for r in old for q,a in r["dialog"]}|{norm(x) for x in blocked_extra}
 candidates=load(p1,"oasst1",trees,questions)+load(p2,"oasst2",trees,questions)
 seen_t=set();seen_q=set(questions);records=[]
 for r in sorted(candidates,key=lambda x:hashlib.sha256((x["source"]+x["tree"]).encode()).hexdigest()):
  qs={norm(q) for q,a in r["dialog"]}
  # no exact prompt duplicates or overlapping conversation trees between splits/sources.
  if r["tree"] in seen_t or qs&seen_q:continue
  seen_t.add(r["tree"]);seen_q.update(qs);records.append(r)
 for r in records:
  n=int(hashlib.sha256(("v16-split-"+r["tree"]).encode()).hexdigest()[:8],16)%100
  r["split"]="train" if n<82 else "dev" if n<91 else "audit"
 return records
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--oasst1",required=True);p.add_argument("--oasst2",required=True);p.add_argument("--prior",required=True);p.add_argument("--out",required=True);a=p.parse_args()
 from .v9_data import reserved
 rs=prepare(a.oasst1,a.oasst2,a.prior,reserved())
 assert len(rs)>=100 and sum(r["split"]=="train" for r in rs)>=75 and all(sum(r["split"]==k for r in rs)>=8 for k in ("dev","audit")), "Insufficient neutral vetted dialogues"
 Path(a.out).write_text(json.dumps(rs,ensure_ascii=False,indent=2)+"\n")
 print("V16_REAL_CONVERSATION_POOL",json.dumps(dict(count=len(rs),splits=dict(collections.Counter(r["split"] for r in rs)),multiturn=sum(len(r["dialog"])>1 for r in rs)),ensure_ascii=False))
