"""Public Russian TyDiQA-GoldP, extractive answer spans, neutral subset with original attribution.
Generated Tatoeba operations are deterministic TRAINING tasks, not runtime response rules.
"""
import argparse,collections,hashlib,json,re,unicodedata,urllib.parse,random
from pathlib import Path
TYDI_SHA="f6eb7e3460ebb18ae1c2d1afb0a682b9674e308178d22a0463fe7d8ddaa282f5"
TATOEBA_SHA="139733b9ff578032cd0f92bb4b4833d85c8cc47de03c77a573da45bae1726484"
SAFE=re.compile(r"растен|животн|птиц|рыб[а-яё]|дерев|цвет[а-яё]|лес|климат|погод|облак|солнц|планет|зв[её]зд|космос|лун|океан|мор[ея]|рек[иау]|оз[её]р|гора|гор[ньыа]|географ|математ|физик|хими[яи]|биолог|язык[а-яё]|слово|литератур|писател|книг|музык|живопис|театр|кинематограф|фильм|искусств|архитектур|спортив|компьютер|программ|электрон|технолог|наук|школ|университет|еда|кулин|пищ|хлеб|чай|кофе|транспорт|железнодорож|автомобил|поезд|паровоз|машин[а-яё]|инструмент|зву[кч]|свет|памятник|музей|культур",re.I)
BAD=re.compile(r"военн|воен|эвакуир|император|императриц|революц|цар[ьяю]|ссср|родил[а-яё]*|умер[а-яё]*|сконч[а-яё]*|арм[ия]|войн|битв|боев|оруж|взрыв|бомб|террор|стрел|пистолет|уби[йт]|убий|насили|труп|смерт|погиб|ранен|суицид|самоуб|наркот|секс|порно|изнасил|педоф|эроти|мастур|генитал|интим|президент|политик|путин|сталин|гитлер|трамп|байден|украин|вооруж|нацист|фаш|расизм|религи|сект|гей|лгбт|трансген|лечени|диагноз|болезн|депрес|таблет|лекар|врач|инвест|банкрот|кредит|ипотек|финанс|налог|правов|судеб|преступ|взлом|хакер|парол|существующ[а-я]+ ключ|чатгпт|chatgpt|openassistant|openai|gpt|игнориру|персональн|номер телефон|паспорт|http|www\.|@|бляд|хуй|пизд|ебан|сука|дерьм|говно|шлюх|алкогол|водк|пив[оа]|марихуан|героин|кокаин|табак|вейп|кров[а-яё]*|мошенн|граб|медицин|рак[а-яё]*|инсульт|инфаркт|полицей|тюрьм|арест|угроз|катастроф|пожар|\b[<>]\b",re.I)
def norm(s):return " ".join(re.sub(r"[^а-яёa-z0-9]+"," ",unicodedata.normalize("NFKC",s).casefold().replace("ё","е")).split())
def clean(s):return re.sub(r"\s+"," ",unicodedata.normalize("NFKC",s)).strip()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
 return h.hexdigest()
def split_group(g):
 h=int(hashlib.sha256(("v12-tydi-title:"+g).encode()).hexdigest()[:8],16)%100
 return "audit" if h<10 else "dev" if h<20 else "train"
def tidy_qa(src,blocked):
 assert sha(src)==TYDI_SHA
 rows=[];seen=set();counts=collections.Counter()
 for line in open(src,encoding="utf-8"):
  r=json.loads(line);counts["read"]+=1
  if r["language"]!="russian":continue
  q=clean(r["question_text"]);title=clean(r["document_title"]);raw=r["passage_text"]
  if not 12<=len(q)<=180 or not q.endswith("?") or norm(q) in blocked or norm(q) in seen:continue
  if BAD.search(q+" "+title) or not SAFE.search(q+" "+title+" "+raw[:500]):continue
  if not r["answers"]:continue
  a=r["answers"][0];ans=clean(a["text"])
  if not 1<=len(ans)<=100 or BAD.search(ans):continue
  try:
   bs=raw.encode();start=int(a["start_byte"]);end=int(a["limit_byte"])
   if clean(bs[start:end].decode())!=ans:continue
   # Context window around the human-annotated answer, full sentences where feasible.
   i=len(bs[:start].decode());j=len(bs[:end].decode())
  except (ValueError,UnicodeError,KeyError):continue
  lo=max(0,i-280);hi=min(len(raw),j+280)
  if lo:
   cut=raw.rfind(". ",lo,i)
   if cut>=lo:lo=cut+2
   else:
    cut=raw.find(" ",lo,i)
    if cut>=lo:lo=cut+1
  if hi<len(raw):
   cut=raw.find(". ",j,hi)
   if cut>=j:hi=cut+1
   else:
    cut=raw.rfind(" ",j,hi)
    if cut>j:hi=cut
  context=clean(raw[lo:hi])
  if len(context)<80 or len(context)>700 or ans not in context or BAD.search(context):continue
  if not SAFE.search(context):continue
  if any(t in context for t in ("<",">","http","@","{{","}}")):continue
  # Questions and context remain human-authored; wrapper is task instruction, no answer in prompt except source passage.
  split=split_group(norm(title));seen.add(norm(q))
  rows.append(dict(kind="tydi",id=r["id"],title=title,source_url="https://ru.wikipedia.org/wiki/"+urllib.parse.quote(title.replace(" ","_")),split=split,question=q,context=context,answer=ans,license="TyDiQA Apache-2.0; Wikipedia text CC BY-SA; source article/history attribution"))
 rng=random.Random(1212);rng.shuffle(rows);out=[]
 limits={"train":3200,"dev":200,"audit":200};per=collections.Counter();tot=collections.Counter()
 for r in rows:
  k=(r["split"],norm(r["title"]))
  if per[k]>=8 or tot[r["split"]]>=limits[r["split"]]:continue
  per[k]+=1;tot[r["split"]]+=1;out.append(r)
 return out,dict(read=counts["read"],filtered=len(rows),selected=dict(tot))
def make_instruction(src,blocked):
 assert sha(src)==TATOEBA_SHA
 rows=[json.loads(line) for line in open(src)];rng=random.Random(1212);rng.shuffle(rows)
 limits={"train":6400,"dev":200,"audit":200};counts=collections.Counter();out=[]
 query_forms={
  "first":["Назови первое слово в предложении: «{}»","Какое слово стоит в начале фразы «{}»?","Выпиши только первое слово: «{}»"],
  "last":["Назови последнее слово в предложении: «{}»","Какое последнее слово в фразе «{}»?","Выпиши крайнее справа слово: «{}»"],
  "third":["Какое третье слово в предложении «{}»?","Выпиши слово под номером три: «{}»","Что стоит третьим в этой строке: «{}»?"],
  "count":["Сколько слов в предложении «{}»?","Посчитай слова, не учитывая знаки препинания: «{}»","Укажи число слов в строке: «{}»"],
  "reverse_pair":["Последнее и первое слова предложения «{}» запиши именно в таком порядке через запятую.","Из фразы «{}» выпиши сначала последнее, потом первое слово через запятую.","Укажи два слова через запятую: последнее, затем первое из «{}»"],
  "quoted_word":["В предложении «{}» какое слово идёт после первого?","Какое второе слово в этой фразе: «{}»?","Выпиши слово под номером два из строки «{}»"],
 }
 for row in rows:
  split=row["split"]
  if counts[split]>=limits[split]:continue
  text=row["text"];words=re.findall(r"[А-Яа-яЁё]+(?:-[А-Яа-яЁё]+)*",text)
  if not 5<=len(words)<=18 or norm(text) in blocked:continue
  op=list(query_forms)[counts[split]%len(query_forms)]
  a={"first":words[0],"last":words[-1],"third":words[2],"count":str(len(words)),"reverse_pair":words[-1]+", "+words[0],"quoted_word":words[1]}[op]
  q=rng.choice(query_forms[op]).format(text)
  if norm(q) in blocked:continue
  out.append(dict(kind="operation",operation=op,id=row["id"],source_url=row["source_url"],split=split,question=q,answer=a,license=row["license"]))
  counts[split]+=1
 return out,dict(counts)
def main():
 p=argparse.ArgumentParser();p.add_argument("--tydi",required=True);p.add_argument("--tatoeba",required=True);p.add_argument("--blocked",required=True);p.add_argument("--out",required=True);a=p.parse_args()
 blocked=set(json.load(open(a.blocked)));tydi,tc=tidy_qa(a.tydi,blocked);ops,oc=make_instruction(a.tatoeba,blocked)
 assert tc["selected"]["train"]>=400 and tc["selected"]["dev"]>=20 and tc["selected"]["audit"]>=20,tc
 assert oc["train"]>=5000
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 dest=out/"instruction-v12.jsonl"
 with dest.open("w",encoding="utf-8") as f:
  for r in tydi+ops:f.write(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n")
 report=dict(tydi_source="TyDiQA-GoldP v1.1 Russian original-language human QA",tydi_url="https://github.com/google-research-datasets/tydiqa",tydi_mirror_revision="7d69b53c9c8187ae7e21d8441362efa1a7e3013d",tydi_sha256=TYDI_SHA,tydi_counts=tc,tatoeba_sha256=TATOEBA_SHA,operation_counts=oc,output_sha256=sha(dest),split_method="TyDi title-group hash and exact question dedup; Tatoeba inherits prior sentence-group split, one operation per source sentence. No external model or inference rules.")
 (out/"instruction-manifest.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
 print(json.dumps(report,ensure_ascii=False))
if __name__=="__main__":main()
