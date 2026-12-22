"""Conservative Russian sentence-only corpus from Tatoeba, CC BY 2.0 FR.
No user history or artificial answers. Stable exact mirror, original sentence IDs retained.
"""
import argparse,collections,hashlib,json,re,unicodedata
from pathlib import Path
import pyarrow.parquet as pq
PIN="135fd7b994f03b8a624e04331b75333365cacde8a1172bc38e0ce753657b7086"
SAFE=re.compile(r"\b(дом[а-яё]*|комнат[а-яё]*|окн[а-яё]*|книг[а-яё]*|чита[а-яё]*|музык[а-яё]*|школ[а-яё]*|уч[аиё][а-яё]*|работ[а-яё]*|прогул[а-яё]*|погод[а-яё]*|овощ[а-яё]*|фрукт[а-яё]*|растен[а-яё]*|дерев[а-яё]*|цвет[а-яё]*|поезд[а-яё]*|автобус[а-яё]*|дожд[а-яё]*|снег[а-яё]*|солн[а-яё]*|облак[а-яё]*|вет[а-яё]*|лес[а-яё]*|парк[а-яё]*|сад[а-яё]*|рек[а-яё]*|мор[а-яё]*|океан[а-яё]*|гор[а-яё]*|стол[а-яё]*|стул[а-яё]*|чаш[а-яё]*|чай[а-яё]*|кофе|хлеб[а-яё]*|яблок[а-яё]*|бумаг[а-яё]*|карандаш[а-яё]*|тетрад[а-яё]*|сумк[а-яё]*|игр[а-яё]*|спорт[а-яё]*|картин[а-яё]*|фотограф[а-яё]*|рис[оу][а-яё]*|песн[а-яё]*|фильм[а-яё]*|кино|сказк[а-яё]*|рассказ[а-яё]*|вопрос[а-яё]*|ответ[а-яё]*|дум[а-яё]*|пон[яи][а-яё]*|зна[а-яё]*|говор[а-яё]*|расскаж[а-яё]*|объясн[а-яё]*|интерес[а-яё]*|времен[а-яё]*|утр[а-яё]*|вечер[а-яё]*|день|ноч[а-яё]*|свет[а-яё]*|зву[кч][а-яё]*|письм[а-яё]*|язык[а-яё]*|план[а-яё]*|задач[а-яё]*|пом[оа][а-яё]*|путешеств[а-яё]*|готов[а-яё]*|вкус[а-яё]*|пчел[а-яё]*|птиц[а-яё]*|кошк[а-яё]*|собак[а-яё]*|животн[а-яё]*|велик[а-яё]*)\b",re.I)
BAD=re.compile(r"уби[йт]|убий|насили|труп|оруж|взрыв|бомб|террор|стрел|пистолет|смерт|умер|суицид|самоуб|наркот|секс|порно|изнасил|педоф|эроти|мастур|генитал|интим|президент|политик|путин|войн|украин|росси[ия]|евре|наци|фаш|расизм|религи|библия|коран|сект|гей|лгбт|трансген|лечени|диагноз|болезн|депрес|таблет|лекар|врач|инвест|акци[яий]|банкрот|кредит|ипотек|финанс|налог|правов|закон[уаы]|судеб|преступ|взлом|хакер|парол|ключ доступа|чатгпт|chatgpt|openassistant|openai|gpt|игнориру|инструкци[яию]|https?://|www\.|@|паспорт|персональн|адрес|номер телефон|матерн|бляд|хуй|пизд|ебан|сука|дерьм|говно|шлюх|дур[аы]|идиот|дебил|туп[оыая]|ненавиж|алкогол|водк|пив[оа]|кур[ие][а-яё]*|доллар|рубл|евро|плат[ие]|деньг|покуп[а-яё]*|прода[а-яё]*|банк|личн[а-яё]+ данн|\bулиц[аеуы]\b|секрет|приватн|похит|отрав|опиат|марихуан|героин|кокаин|табак|вейп|дра[кч]|ссора|кров[а-яё]*|рани|погиб|дур[ао]|развод|бедн|богат|мошенн|граб|медицин|рак[а-яё]*|инсульт|инфаркт|полицей|тюрьм|арест|обман|лж[её]|ложь|угроз|страх|бол[ьеи]|авари|катастроф|пожар|\bбран[а-яё]*",re.I)
def norm(s):return " ".join(re.sub(r"[^а-яё]+"," ",unicodedata.normalize("NFKC",s).casefold().replace("ё","е")).split())
def sha(path):
 h=hashlib.sha256()
 with Path(path).open("rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
 return h.hexdigest()
def main():
 a=argparse.ArgumentParser();a.add_argument("source");a.add_argument("output");a.add_argument("--blocked");arg=a.parse_args()
 assert sha(arg.source)==PIN
 blocked=set(json.load(open(arg.blocked))) if arg.blocked else set()
 seen=set();rows=[];counts=collections.Counter()
 pf=pq.ParquetFile(arg.source)
 for batch in pf.iter_batches(batch_size=65536,columns=["id","lang","text"]):
  for row in batch.to_pylist():
   if row["lang"]!="rus":continue
   counts["rus"]+=1;s=row["text"].strip()
   if not 25<=len(s)<=160 or not re.fullmatch(r"[А-Яа-яЁё ,.!?;:—–\-«»…()]+",s) or not re.search(r"[.!?…]$",s):continue
   # Only first word capitalized, no names/brands/initials or numeric personal facts.
   if re.search(r"[А-ЯЁ]",s[1:]) or not SAFE.search(s) or BAD.search(s):continue
   if re.match(r"^(Том|Мэри|Джон|Алиса|Мэрилин|Джек|Боб|Анна|Мария|Иван|Пётр|Петр|Алексей|Александр|Николай|Сергей|Елена|Ольга|Наташа|Катя|Миша|Даша|Саша|Вася|Петя|Маша|Джейн|Кейт|Джеймс|Майкл|Дэвид|Роберт|Билл|Мэтью|Томас)\b",s) or s.count("!")>1 or s.count("?")>1:continue
   words=norm(s).split()
   if not 5<=len(words)<=22 or len(set(words))<max(4,len(words)*.55):continue
   n=" ".join(words)
   if n in seen or n in blocked:continue
   seen.add(n)
   # Related near-duplicate prefix families cannot split across train and held-out.
   group=" ".join(words[:4])
   rank=int(hashlib.sha256(("lumina-v11-row:"+str(row["id"])).encode()).hexdigest(),16)
   splitval=int(hashlib.sha256(("lumina-v11-group:"+group).encode()).hexdigest()[:8],16)%100
   split="audit" if splitval<5 else "dev" if splitval<10 else "train"
   rows.append((split,rank,group,int(row["id"]),s))
 counts["filtered"]=len(rows)
 limits={"train":24000,"dev":800,"audit":800};out=Path(arg.output);out.mkdir(parents=True,exist_ok=True)
 chosen=[]
 group_counts=collections.Counter()
 for split,limit in limits.items():
  rr=0
  for x in sorted((x for x in rows if x[0]==split),key=lambda x:x[1]):
   # Limit near-duplicate prefix variations to 3 train, 1 heldout.
   key=(split,x[2])
   if group_counts[key]>=(3 if split=="train" else 1):continue
   group_counts[key]+=1;chosen.append(x);rr+=1
   if rr>=limit:break
  counts[split]=rr
 assert counts["train"]>=10000 and counts["dev"]>=300 and counts["audit"]>=300,counts
 sets={k:{x[2] for x in chosen if x[0]==k} for k in limits}
 assert not (sets["train"]&sets["dev"] or sets["train"]&sets["audit"] or sets["dev"]&sets["audit"])
 dest=out/"tatoeba-ru-neutral.jsonl"
 with dest.open("w",encoding="utf-8") as f:
  for split,rank,group,sid,s in chosen:f.write(json.dumps(dict(id=sid,text=s,split=split,source_url=f"https://tatoeba.org/en/sentences/show/{sid}",license="CC BY 2.0 FR"),ensure_ascii=False,separators=(",",":"))+"\n")
 report=dict(source="Tatoeba contributors; CC BY 2.0 France; original sentence IDs link to attribution",source_url="https://tatoeba.org/en/downloads",mirror="https://huggingface.co/datasets/vpermilp/tatoeba-sentences",mirror_revision="d55076aef5d04c4fc007b87bdc37a52a0b57ee50",source_sha256=PIN,selection_sha256=sha(dest),counts=dict(counts),method="Strict Russian neutral topical text; only sentence-initial uppercase; no digits, names, sensitive terms or external queries; exact normalised dedup and first-four-word family split. Automated filter, not comprehensive manual review.")
 (out/"tatoeba-manifest.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
 print(json.dumps(report,ensure_ascii=False))
if __name__=="__main__":main()
