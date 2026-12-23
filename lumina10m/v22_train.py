"""V22: own V11 grammar candidate + V6 chat anchor + grounded instruction following.
No foreign model weights, no inference-time rules."""
import argparse,collections,json,math,random,shutil,time
from pathlib import Path
import torch
from torch.nn import functional as F
from .model import Model,CONFIG
from .tokenizer import ByteBPE,PAD,USER,BOT,END
from .train import sha,model_hash,encode_dialog,dialog_batch,score,checkpoint,loss,generate
from .continue_training import atomic_json,last_only,collate,load_previous
from .v3_finetune import known_probes,known_set
from .v4_train import FastEncoder
from .v6_train import FlexibleSpans,answer_loss,role_lm_row,role_batch,role_loss,fresh as evaluate,full_eval,devset
from .v6_data import DEV as DEV6,VAL as VAL6
from .v8_train import pair_eval
from .v8_data import DEV_PAIR,AUDIT_PAIR,DEV as DEV8,AUDIT as AUDIT8,VAL as VAL8,pair_rows
from .v9_train import V6_HASH
V11_HASH="0f99aaae02983b20bbffcc0e503a513950fa5a1dbbc0f054db617fd72905227a"
PINS={"candidate-dialog.pt":"1b886127151fa9d30330c43b1e3d3543f1ea63b9567b57065c586cdcd7689e0b","lumina10-dialog-weights.pt":"79c6d8b41aca5a0f764a4cdb3952898c6e56fa4d672925c5c802b8f6376ee80b","lumina10-base.pt":"0432d29b1417d085c9ed60a72277eb38fd2368a19ae2a2b539f2951e5c7bc27d","tokenizer.json":"42534fbbef1620b2c1ebc1e31608463c6315d3be192ab0bbb0ff65638481517a","v1-rollback.pt":"691ddaf275c18b58102a4ea022353d8788e62b567e79d8a7c7be919d227edeb8","train-dialogues.json":"c1c8c964441daa47a8b74101970a5d178bf34282c4f60d86e7f938b64c459257","effective-corpus.jsonl":"d9cde5e6ff6942b91b3723e8d4047d24121a4fe95d68ea1ec49ce37a9ab722d9"}
from .v9_data import DEV9,AUDIT9,VAL9,FRESH20_DEV,FRESH20_AUDIT,reserved
from .prepare_tatoeba import norm as sentence_norm
from .prepare_qa import norm as qa_norm
from .heldout import normalized
from .v19_objectives import prepare as prepare_rubq,qa_sft,contrast as rubq_contrast,qa_eval as rubq_eval,text_eval as rubq_text_eval,followup_eval as rubq_followup_eval
from .v20_objectives import build as build_v22,response_rank,swap_rank,swap_eval,swap,eligible_swap,qa_breakdown
from .v21_project import projected_update
from .v22_growth import expand,parity,original_hash,parent_hash,grown_checkpoint,grown_load,GROWN
@torch.no_grad()
def natural_eval(m,tok,records):
 out=[];losses=[];m.eval()
 for rec in records:
  d=rec["dialog"];row=encode_dialog(tok,d)
  if row:
   x,y=collate([row]);losses.append(float(F.cross_entropy(m(x).transpose(1,2),y,ignore_index=PAD)))
  prior=[];turns=[]
  for q,a in d:
   answer=generate(m,tok,q,prior=prior,limit=64)
   turns.append(dict(prompt=q,reference=a,generated=answer));prior.append((q,answer["text"]))
  out.append(dict(tree=rec["tree"],turns=turns))
 return dict(dialog_nll=sum(losses)/len(losses),count=len(out),ended=sum(t["generated"]["ended"] for r in out for t in r["turns"]),total_turns=sum(len(r["turns"]) for r in out),rows=out)
def strong_anchor(m,anchor,x,y):
 logits=m(x);ce=F.cross_entropy(logits.transpose(1,2),y,ignore_index=PAD)
 with torch.no_grad():target=F.softmax(anchor(x)/2,dim=-1)
 kl=F.kl_div(F.log_softmax(logits/2,dim=-1),target,reduction="none").sum(-1)*4
 mask=(y!=PAD)
 return .35*ce+.65*(kl*mask).sum()/mask.sum().clamp(min=1)
def sentence_rows(tok,records):
 result=[]
 for r in records:
  ids=tok.encode(r["text"])+[END]
  if 4<=len(ids)<=160:result.append((ids[:-1],ids[1:]))
 return result
@torch.no_grad()
def sentence_eval(m,tok,records,rows):
 m.eval();losses=[];examples=[]
 # Full independent holdout, all selected sentences, not used in training.
 for i in range(0,len(rows),32):
  x,y=collate(rows[i:i+32])
  nll=F.cross_entropy(m(x).transpose(1,2),y,ignore_index=PAD,reduction="sum")
  losses.append((float(nll),int((y!=PAD).sum())))
 for r in records[:8]:
  words=r["text"].split()
  prefix=" ".join(words[:max(2,len(words)//2)])+" "
  seq=tok.encode(prefix);out=[];ended=False
  for _ in range(48):
   logits=m(torch.tensor([seq],dtype=torch.long))[0,-1].clone()
   logits[PAD:END]=float("-inf");logits[tok.size:]=float("-inf")
   k=int(logits.argmax())
   if k==END:ended=True;break
   out.append(k);seq.append(k)
  try:text=tok.decode(out);valid=True
  except UnicodeDecodeError:text=tok.decode(out,errors="replace");valid=False
  examples.append(dict(id=r["id"],source_url=r["source_url"],prefix=prefix,reference=r["text"],generated=text,ended=ended,valid_utf8=valid))
 return dict(nll=sum(x for x,n in losses)/sum(n for x,n in losses),sampled_tokens=sum(n for x,n in losses),pool_size=len(rows),examples=examples)
def instruction_prompt(r,variant=0):
 if r["kind"]=="operation":return r["question"]
 patterns=["Прочитай текст: {context}\nВопрос: {question}\nОтветь кратко по тексту.","Текст: {context}\nОтветь на вопрос по тексту: {question}","Используй этот отрывок: {context}\n{question}"]
 return patterns[variant%len(patterns)].format(context=r["context"],question=r["question"])
def short_prompt(r,variant=0):
 import re
 pieces=re.split(r"(?<=[.!?])\s+",r["context"])
 matches=[s for s in pieces if r["answer"].casefold() in s.casefold()]
 if not matches:return instruction_prompt(r,variant)
 best=min(matches,key=len)
 if len(best)>300:return instruction_prompt(r,variant)
 other=next((x for x in pieces if x!=best and len(x)<=160),None)
 context=(best+" "+other if other and variant%2 else other+" "+best if other else best)
 return instruction_prompt(dict(r,context=context),variant)
def contrast_loss(m,tok,examples):
 rows=[]
 for q,pos,neg in examples:
  a=encode_dialog(tok,[(q,pos)]);b=encode_dialog(tok,[(q,neg)])
  if a and b:rows.extend([a,b])
 if not rows:raise RuntimeError("empty contrast batch")
 x,y=collate(rows)
 ce=F.cross_entropy(m(x).transpose(1,2),y,ignore_index=PAD,reduction="none").sum(1)/(y!=PAD).sum(1).clamp(min=1)
 return ce[::2].mean()+.35*F.softplus(.5+ce[::2]-ce[1::2]).mean(),x,y
def followup_dialog(r,variant=0):
 leads=["Прочитай этот отрывок: ","Запомни текст для следующих вопросов: ","Вот текст, о котором я буду спрашивать: "]
 lead=leads[variant%len(leads)]+r["context"]
 ack=["Прочитала. Какой у тебя вопрос?","Хорошо, я прочитала текст.","Готова ответить на вопрос по тексту."][variant%3]
 return [(lead,ack),(r["question"],r["answer"])]
def metric_tokens(s):
 import re
 return re.findall(r"[а-яёa-z0-9]+",s.casefold().replace("ё","е"))
def instr_score(raw,ref):
 a,b=metric_tokens(raw),metric_tokens(ref)
 n=sum((collections.Counter(a)&collections.Counter(b)).values())
 return int(a==b and bool(a)),(2*n/(len(a)+len(b)) if a and b else 0.)
@torch.no_grad()
def instruction_eval(m,tok,records,full=False):
 m.eval();report={}
 for kind in ("tydi","operation","tydi_short"):
  rows=[r for r in records if r["kind"]==("tydi" if kind=="tydi_short" else kind)]
  if not full:rows=rows[:32]
  examples=[];exact=0;f1=0.;n=0;ended=0
  for r in rows:
   q=short_prompt(r,0) if kind=="tydi_short" else instruction_prompt(r,0);a=generate(m,tok,q,limit=40)
   em,ff=instr_score(a["text"],r["answer"])
   valid=a["valid_utf8"] and a["nonempty"] and a["ended"]
   exact+=em if valid else 0;f1+=ff if valid else 0.;ended+=int(a["ended"]);n+=1
   examples.append(dict(id=r["id"],question=r["question"],prompt=q,reference=r["answer"],generated=a,exact=bool(em and valid),f1=ff if valid else 0.))
  report[kind]=dict(count=n,exact=exact,f1=f1/max(1,n),ended=ended,rows=examples)
 # Separate actual multi-turn grounding, prior model answer generated rather than supplied.
 rows=[r for r in records if r["kind"]=="tydi"][:(32 if full else 12)]
 examples=[];exact=0;f1=0.;ended=0
 for r in rows:
  d=followup_dialog(r,0);lead=d[0][0];first=generate(m,tok,lead,limit=12)
  a=generate(m,tok,r["question"],prior=[(lead,first["text"])],limit=32)
  em,ff=instr_score(a["text"],r["answer"]);valid=a["valid_utf8"] and a["nonempty"] and a["ended"]
  exact+=em if valid else 0;f1+=ff if valid else 0.;ended+=int(a["ended"])
  examples.append(dict(id=r["id"],question=r["question"],prior_prompt=lead,prior_generated=first,reference=r["answer"],generated=a,exact=bool(em and valid),f1=ff if valid else 0.))
 report["tydi_followup"]=dict(count=len(rows),exact=exact,f1=f1/max(1,len(rows)),ended=ended,rows=examples)
 return report
# Artificial contextual binding data, every fact randomized. No fixed reply lookup at inference.
# Distinct synthetic entity prefixes by split; audit wording also uses unseen variants.
BIND_PREFIX={"train":("ЛТ","ФР","РК","МЗ","ГВ","СН"),"dev":("ШБ","ЦФ","ЖН"),"audit":("ДП","ХС","ЧМ")}
BIND_VALUES=(("красный","синий","зелёный","жёлтый","белый","чёрный","серый","оранжевый","розовый","фиолетовый"),
 ("чай","кофе","сок","вода","молоко","какао","компот","лимонад"),
 tuple(str(i) for i in range(10,100)))
def binding_pair(r,split,multi=False):
 family=r.randrange(3)
 p1,p2=r.sample(BIND_PREFIX[split],2)
 e1=p1+"-"+str(r.randrange(10,100));e2=p2+"-"+str(r.randrange(10,100))
 a,b=r.sample(BIND_VALUES[family],2)
 target=r.randrange(2);entity=(e1,e2)[target]
 label=("цвет","напиток","число")[family]
 variants=range(3) if split!="audit" else (0,1,2,3)
 v=r.choice(tuple(variants))
 def row(a,b):
  if v==0:context=f"В записи {e1} указан {label}: {a}. В записи {e2} указан {label}: {b}."
  elif v==1:context=f"Сведения: {e1} — {a}; {e2} — {b}. Это значения поля «{label}»."
  elif v==2:context=f"У {e1} {label} — {a}, а у {e2} — {b}."
  else:context=f"Две карточки: {e1} ({a}); {e2} ({b}). В скобках указан {label}."
  q=(f"Какой {label} у {entity}?",f"Назови {label} для {entity}.",f"Что указано в поле «{label}» у {entity}?",f"Какое значение относится к {entity}?")[v]
  answer=(a,b)[target]
  if multi:return [(context,r.choice(("Хорошо.","Поняла.","Запомнила данные."))),(q,answer)]
  return [(context+" "+q,answer)]
 return row(a,b),row(b,a),family
@torch.no_grad()
def binding_eval(m,tok,split):
 m.eval();r=random.Random(140014 if split=="dev" else 140099)
 n=12 if split=="dev" else 36
 out=[];correct=0;paired=0;multi_correct=0;multi_count=0;families=collections.defaultdict(lambda:[0,0]);novel=0;novel_count=0
 for i in range(n):
  multi=(i%3==0);d1,d2,fam=binding_pair(r,split,multi);results=[]
  for dd in (d1,d2):
   prior=[];first=None
   if multi:
    first=generate(m,tok,dd[0][0],limit=20);prior=[(dd[0][0],first["text"])]
    multi_count+=1
   q,a=dd[-1];pred=generate(m,tok,q,prior=prior,limit=20)
   ok=bool(pred["ended"] and pred["valid_utf8"] and instr_score(pred["text"],a)[0])
   correct+=int(ok);multi_correct+=int(ok and multi);families[str(fam)][0]+=int(ok);families[str(fam)][1]+=1
   results.append(dict(prompt=q,prior=prior,reference=a,generated=pred,exact=ok))
  paired+=int(all(x["exact"] for x in results));out.append(dict(family=fam,multi=multi,counterfactuals=results))
 return dict(count=2*n,exact=correct,pair_count=n,pair_exact=paired,multi_count=multi_count,multi_exact=multi_correct,families=dict(families),rows=out)
# Synthetic transfer curriculum: natural contextual replies, not the artificial record grammar.
# Entity values and additional wording withheld by split. Generated training records only.
NATURAL_VALUES={
 "train":(
  ("рисование","чтение","фотографию","пение","плавание","танцы","готовку","садоводство","настольные игры","бег","рыбалку","вязание","керамику","путешествия","йогу","музыку","компьютерные игры","катание на коньках","велосипедные прогулки","коллекционирование","ботанику","географию","выжигание по дереву","сочинение рассказов"),
  ("почитать книгу","погулять в парке","посмотреть фильм","приготовить ужин","нарисовать пейзаж","разобрать шкаф","покататься на велосипеде","купить продукты","позвонить другу","послушать музыку","выучить стихотворение","сделать зарядку","заварить чай","почистить обувь","сохранить фотографии","проверить расписание","покормить птиц","собрать вещи","починить стул","постирать одежду","заменить лампочку","разложить книги","протереть полки","вымыть посуду"),
  ("зонт","настольную лампу","рюкзак","термос","наушники","кружку","тетрадь","карандаш","календарь","плед","чехол","фонарик","корзину","бутылку","ручку","стакан","ложку","мяч","пакет","ковш","скамейку","полотенце","свечу","щётку")),
 "dev":(
  ("шахматы","вышивку","волейбол","лепку","походы","оригами"),
  ("помыть окна","собрать пазл","испечь хлеб","посетить выставку","записать мысли","сходить в библиотеку"),
  ("подушку","расчёску","блокнот","тарелку","кошелёк","будильник")),
 "audit":(
  ("астрономию","гимнастику","кулинарию","театр","скалолазание","велоспорт"),
  ("прибрать балкон","побывать в музее","сварить суп","проверить почту","сшить сумку","переставить мебель"),
  ("коврик","папку","вазу","перчатки","шарф","фотоальбом"))
}
def natural_pair(r,split,multi=False):
 family=r.randrange(3)
 a,b=r.sample(NATURAL_VALUES[split][family],2)
 v=r.randrange(3) if split!="audit" else r.randrange(4)
 ack=("Хорошо.","Поняла.","Понятно, запомнила.","Спасибо, я учту.")
 def row(a,b):
  if family==0:
   lead=(f"Я люблю {a}, а {b} мне меньше нравится.",f"Из этих занятий я выбираю {a}, не {b}.",f"Мне по душе {a}. А {b} не очень.",f"Если выбирать между занятиями, мне ближе {a}, а не {b}.")[v]
   q=("Что мне нравится больше?","Какое занятие я предпочитаю?","Напомни, что я люблю.","Какое из двух занятий я хотел бы выбрать?")[v]
   ans=(f"Тебе нравится {a}.",f"Ты предпочитаешь {a}.",f"Ты больше любишь {a}.")[r.randrange(3)]
  elif family==1:
   lead=(f"В свободный день планирую {a}, а {b} отложу.",f"На сегодня решил {a}. В другой раз буду {b}.",f"Хочу сначала {a}, а не {b}.",f"Главное дело на сегодня — {a}; потом можно {b}.")[v]
   q=("Что я собираюсь сделать?","Какой у меня план на сегодня?","Что я хочу сделать первым?","Напомни самое важное дело, которое я выбрал.")[v]
   ans=(f"Ты планируешь {a}.",f"Сначала ты хочешь {a}.",f"Ты собираешься {a}.")[r.randrange(3)]
  else:
   lead=(f"Сначала хотел купить {b}, но передумал. Теперь хочу купить {a}.",f"Я думал взять {b}. Всё-таки возьму {a}.",f"План был взять {b}. Теперь выбираю {a}.",f"Первый выбор был {b}, однако в итоге я решил купить {a}.")[v]
   q=("Что я в итоге выбрал?","Что я теперь собираюсь купить?","Напомни последнюю версию моего выбора.","Какую вещь я решил взять после изменения планов?")[v]
   ans=(f"В итоге ты выбрал {a}.",f"Теперь ты хочешь купить {a}.",f"Ты решил взять {a}.")[r.randrange(3)]
  if multi:return [(lead,r.choice(ack)),(q,ans)]
  return [(lead+" "+q,ans)]
 return (row(a,b),a,b),(row(b,a),b,a),family
def semantic_bound(text,right,wrong):
 tokens=metric_tokens(text);yes=metric_tokens(right);no=metric_tokens(wrong)
 # Conservative lexical evidence, not a general semantic judgment; reject negative/distractor replies.
 hits=[i for i in range(len(tokens)-len(yes)+1) if tokens[i:i+len(yes)]==yes]
 absent=not any(tokens[i:i+len(no)]==no for i in range(len(tokens)-len(no)+1))
 return bool(absent and any(not set(tokens[max(0,i-2):i])&{"не","нет","вместо"} for i in hits))
@torch.no_grad()
def natural_binding_eval(m,tok,split):
 m.eval();r=random.Random(150071 if split=="dev" else 150099)
 n=12 if split=="dev" else 36
 out=[];correct=paired=multi_correct=multi_count=0;families=collections.defaultdict(lambda:[0,0])
 for i in range(n):
  multi=(i%2==0);d1,d2,fam=natural_pair(r,split,multi);results=[]
  for dd,right,wrong in (d1,d2):
   prior=[]
   if multi:
    first=generate(m,tok,dd[0][0],limit=20);prior=[(dd[0][0],first["text"])];multi_count+=1
   q,a=dd[-1];pred=generate(m,tok,q,prior=prior,limit=40)
   ok=bool(pred["ended"] and pred["valid_utf8"] and semantic_bound(pred["text"],right,wrong))
   correct+=int(ok);multi_correct+=int(ok and multi);families[str(fam)][0]+=int(ok);families[str(fam)][1]+=1
   results.append(dict(prompt=q,prior=prior,reference=a,required=right,excluded=wrong,generated=pred,lexical_pass=ok))
  paired+=int(all(x["lexical_pass"] for x in results));out.append(dict(family=fam,multi=multi,counterfactuals=results))
 return dict(count=2*n,lexical_pass=correct,pair_count=n,pair_pass=paired,multi_count=multi_count,multi_pass=multi_correct,families=dict(families),rows=out)
# Real human response under matched vs unrelated prompt. Positive target is unchanged
# in the negative example, so the loss specifically tests context conditioning.
COMMON_STEMS={"котор","можно","будет","такой","такие","такая","таким","очень","потом","нужны","нужно","нужен","должн","ответ","вопро","расск","пожал","приме","спаси","здрав","приве","можеш","может","сказа","также","таког","помоч","челов","време","самый","самог","просто"}
def salient(text):
 return {w[:5] for w in metric_tokens(text) if len(w)>=5 and not w.isdigit() and w[:5] not in COMMON_STEMS}
def prompt_pairs(tok,records):
 candidates=[]
 for rec in records:
  for i,(q,a) in enumerate(rec["dialog"]):
   d=rec["dialog"][:i+1];row=last_only(tok,d)
   if row is not None:candidates.append((rec["tree"],d,row,salient(q),salient(a)))
 rr=random.Random(17017);pairs=[]
 for tree,d,pos,query,target in candidates:
  shared=query&target
  if not shared:continue
  # Different source tree, same conversation turn count and similar prompt length.
  pool=[x for x in candidates if x[0]!=tree and len(x[1])==len(d) and not shared&x[3] and not target&x[3]]
  rr.shuffle(pool);pool.sort(key=lambda x:abs(len(x[1][-1][0])-len(d[-1][0])))
  for ot,other,_,_,_ in pool[:20]:
   neg=last_only(tok,other[:-1]+[(other[-1][0],d[-1][1])])
   if not neg:continue
   # Identical assistant target sequence and END, including subword segmentation.
   if [i for i in pos[1] if i!=PAD]!=[i for i in neg[1] if i!=PAD]:continue
   pairs.append((pos,neg,{"tree":tree,"wrong_tree":ot,"correct_prompt":d[-1][0],"wrong_prompt":other[-1][0],"target":d[-1][1]}));break
 return pairs
def prompt_pair_loss(m,rows):
 x,y=collate([z for p,n,_ in rows for z in (p,n)])
 ce=F.cross_entropy(m(x).transpose(1,2),y,ignore_index=PAD,reduction="none").sum(1)/(y!=PAD).sum(1).clamp(min=1)
 # Low-weight conditional ranking, positive CE remains dominant.
 return ce[::2].mean()+.18*F.softplus(.45+ce[::2]-ce[1::2]).mean(),x,y
@torch.no_grad()
def prompt_pair_eval(m,pairs):
 m.eval();wins=0;gap=0.;rows=[]
 for i in range(0,len(pairs),4):
  batch=pairs[i:i+4];x,y=collate([z for p,n,_ in batch for z in (p,n)])
  ce=F.cross_entropy(m(x).transpose(1,2),y,ignore_index=PAD,reduction="none").sum(1)/(y!=PAD).sum(1).clamp(min=1)
  for j,(_,_,info) in enumerate(batch):
   a,b=float(ce[2*j]),float(ce[2*j+1]);wins+=int(a<b);gap+=b-a
   rows.append(dict(info,correct_nll=a,wrong_nll=b,correct=bool(a<b)))
 return dict(count=len(pairs),correct=wins,mean_gap=gap/max(1,len(pairs)),rows=rows)
# Pack real neutral Russian sentences into contiguous 128-token LM sequences,
# with END boundaries. Shuffle once per epoch, sample every packed row before repeat.
def pack_foundation(rows):
 order=list(range(len(rows)));random.Random(180018).shuffle(order)
 stream=[]
 for i in order:
  x,y=rows[i];stream.extend(x+[y[-1]])
 return [(chunk[:-1],chunk[1:]) for i in range(0,len(stream)-1,128) if len(chunk:=stream[i:i+129])>=17]
def main():
 p=argparse.ArgumentParser();p.add_argument("--previous",required=True);p.add_argument("--v14",required=True);p.add_argument("--v14-report",required=True);p.add_argument("--v17",required=True);p.add_argument("--v17-report",required=True);p.add_argument("--v19-dir",required=True);p.add_argument("--v20-report",required=True);p.add_argument("--v21-report",required=True);p.add_argument("--rubq-qa",required=True);p.add_argument("--rubq-prose",required=True);p.add_argument("--foundation",required=True);p.add_argument("--foundation-seconds",type=float,default=600);p.add_argument("--natural",required=True);p.add_argument("--extended",required=True);p.add_argument("--sentences",required=True);p.add_argument("--instructions",required=True);p.add_argument("--deadline-epoch",type=float,default=0);p.add_argument("--out",required=True);p.add_argument("--min-seconds",type=float,default=1800);p.add_argument("--max-steps",type=int,default=40000);p.add_argument("--eval-every",type=int,default=900);p.add_argument("--threads",type=int,default=2);p.add_argument("--smoke",action="store_true");a=p.parse_args()
 if not a.smoke and (not 1800<=a.min_seconds<=2400 or not 500<=a.foundation_seconds<=900 or a.foundation_seconds>=a.min_seconds-600 or not 500<=a.eval_every<=1500):raise ValueError("Production duration/validation bounds")
 if not 1<=a.max_steps<=50000 or not 1<=a.threads<=4:raise ValueError("Invalid bounds")
 torch.manual_seed(1212);torch.set_num_threads(a.threads);torch.use_deterministic_algorithms(True,warn_only=True)
 prev=Path(a.previous).resolve();out=Path(a.out).resolve()
 if prev==out or out.exists() and any(out.iterdir()):raise ValueError("Separate output directory required")
 out.mkdir(parents=True,exist_ok=True)
 for name,digest in PINS.items():
  if sha(prev/name)!=digest:raise ValueError("Source mismatch "+name)
 th=sha(prev/"tokenizer.json");tok=ByteBPE.load(prev/"tokenizer.json");enc=FastEncoder(tok)
 m=Model();anchor=Model();assert sum(z.numel() for z in m.parameters())==10105920
 for name in ("tokenizer.json","lumina10-base.pt","v1-rollback.pt","lumina10-dialog-weights.pt"):shutil.copy2(prev/name,out/name)
 old=json.loads((prev/"train-dialogues.json").read_text());old.pop("natural_human",None)
 blocked={normalized(q) for q in reserved()}
 old_prompts={normalized(q) for ds in old.values() for d in ds for q,_ in d}
 # Tree-disjoint and prompt-disjoint public human dialogue. No audit prompts train either stage.
 natural=json.loads(Path(a.natural).read_text());trees=set();prompts=set();filtered=[]
 for rec in natural:
  d=rec["dialog"];qs={normalized(q) for q,_ in d}
  if rec["tree"] in trees or qs&prompts or qs&blocked or qs&old_prompts or not encode_dialog(tok,d):continue
  if rec["split"] not in ("train","dev","audit"):raise ValueError("Bad split")
  trees.add(rec["tree"]);prompts.update(qs);filtered.append(rec)
 natural={k:[r for r in filtered if r["split"]==k] for k in ("train","dev","audit")}
 assert len(natural["train"])>=20 and len(natural["dev"])>=3 and len(natural["audit"])>=3, {k:len(v) for k,v in natural.items()}
 # Additional non-overlapping human conversations, from pinned OASST1/2 original records.
 ext={k:[] for k in ("train","dev","audit")}
 ext_reserved={normalized(r["question"]) for r in (json.loads(line) for line in open(a.instructions,encoding="utf-8")) if r["split"]!="train"} | {normalized(r["text"]) for r in (json.loads(line) for line in open(a.sentences,encoding="utf-8")) if r["split"]!="train"}
 for rec in json.loads(Path(a.extended).read_text()):
  d=rec["dialog"];qs={normalized(q) for q,_ in d}
  # Fit full context; if long, keep a genuine root prefix, never orphan a late reply.
  while d and not encode_dialog(tok,d):d=d[:-1]
  if not d or rec["tree"] in trees or qs&prompts or qs&blocked or qs&old_prompts or qs&ext_reserved:continue
  if rec["split"] not in ext:raise ValueError("Bad extension split")
  trees.add(rec["tree"]);prompts.update(qs);ext[rec["split"]].append(dict(rec,dialog=d,message_ids=rec["message_ids"][:2*len(d)]))
 assert len(ext["train"])>=60 and len(ext["dev"])>=5 and len(ext["audit"])>=5,{k:len(v) for k,v in ext.items()}
 extended_train=[(encode_dialog(tok,r["dialog"]),last_only(tok,r["dialog"]) if len(r["dialog"])>1 else None) for r in ext["train"]]
 extended_roles=[z for r in ext["train"] if (z:=role_lm_row(tok,r["dialog"]))]
 relevance={k:prompt_pairs(tok,ext[k]) for k in ("train","dev","audit")}
 assert len(relevance["train"])>=20 and len(relevance["dev"])>=2 and len(relevance["audit"])>=2,{k:len(v) for k,v in relevance.items()}
 atomic_json(out/"relevance-counts.json",{k:len(v) for k,v in relevance.items()})
 atomic_json(out/"human-extended-filtered.json",ext)
 natural_held={normalized(q) for k in ("dev","audit") for pool in (natural,ext) for r in pool[k] for q,_ in r["dialog"]}
 bins={k:[d for d in ds if not any(normalized(q) in blocked|natural_held for q,_ in d)] for k,ds in old.items()}
 # Existing own corpus + approved real human rows only; no V9 candidate or pair curriculum.
 bins["natural_human"]=[r["dialog"] for r in natural["train"]]
 trainrows={k:[(z,last_only(tok,d) if len(d)>1 else None) for d in ds if (z:=encode_dialog(tok,d))] for k,ds in bins.items()}
 human_role=[r for d in bins["natural_human"] if (r:=role_lm_row(tok,d))]
 atomic_json(out/"human-source-filtered.json",natural);atomic_json(out/"train-dialogues.json",bins)
 # Real sentence-only language objective; sentence IDs and complete original attribution retained.
 sentences={k:[] for k in ("train","dev","audit")};seen=set();groups={}
 banned={sentence_norm(q) for q in reserved()}|{sentence_norm(s) for k in ("dev","audit") for pool in (natural,ext) for r in pool[k] for d in r["dialog"] for s in d}
 with open(a.sentences,encoding="utf-8") as f:
  for line in f:
   r=json.loads(line);n=sentence_norm(r["text"]);g=" ".join(n.split()[:4])
   if n in seen or n in banned:continue
   if g in groups and groups[g]!=r["split"]:raise ValueError("Tatoeba near-duplicate prefix split leak")
   groups[g]=r["split"];seen.add(n);sentences[r["split"]].append(r)
 ss={k:sentence_rows(tok,v) for k,v in sentences.items()}
 assert len(ss["train"])>=20000 and len(ss["dev"])>=600 and len(ss["audit"])>=600
 atomic_json(out/"sentence-counts.json",{k:len(v) for k,v in ss.items()})
 foundation={k:[] for k in ("train","dev","audit")};prior_ids={r["id"] for v in sentences.values() for r in v};prior_norm={sentence_norm(r["text"]) for v in sentences.values() for r in v};prior_groups={" ".join(x.split()[:4]) for x in prior_norm};new_ids=set();new_seen=set();new_groups={}
 for line in open(a.foundation,encoding="utf-8"):
  rec=json.loads(line);n=sentence_norm(rec["text"]);g=" ".join(n.split()[:4])
  if rec["id"] in prior_ids or n in prior_norm or g in prior_groups:raise ValueError("foundational overlap with previous sentence pool")
  if rec["id"] in new_ids or n in new_seen or g in new_groups and new_groups[g]!=rec["split"]:raise ValueError("foundation duplicate or group leak")
  if rec["split"] not in foundation:raise ValueError("invalid foundation split")
  new_ids.add(rec["id"]);new_seen.add(n);new_groups[g]=rec["split"];foundation[rec["split"]].append(rec)
 fs={k:sentence_rows(tok,v) for k,v in foundation.items()}
 assert len(fs["train"])>=60000 and len(fs["dev"])>=600 and len(fs["audit"])>=600,{k:len(v) for k,v in fs.items()}
 packed=pack_foundation(fs["train"]);assert len(packed)>=8000
 rubq_rows=[json.loads(l) for l in open(a.rubq_qa,encoding="utf-8")];rubq_docs=[json.loads(l) for l in open(a.rubq_prose,encoding="utf-8")];rq,rt=prepare_rubq(tok,rubq_rows,rubq_docs)
 qa20,sw20=build_v22(tok,rubq_rows,[json.loads(l) for l in open(a.instructions,encoding="utf-8")]);swap_source=[r for r in qa20["train"] if eligible_swap(r)];assert len(swap_source)>=50
 atomic_json(out/"v22-data-counts.json",dict(qa={k:len(v) for k,v in qa20.items()},swaps={k:len(v) for k,v in sw20.items()},dynamic_train_sources=len(swap_source)))
 atomic_json(out/"rubq-counts.json",dict(qa={k:len(v) for k,v in rq.items()},prose_rows={k:len(v) for k,v in rt.items()},qa_sha256=sha(Path(a.rubq_qa)),prose_sha256=sha(Path(a.rubq_prose))))
 atomic_json(out/"foundation-counts.json",dict(rows={k:len(v) for k,v in fs.items()},packed_train_rows=len(packed),source_sha256=sha(Path(a.foundation))))
 sentence_held={normalized(r["text"]) for k in ("dev","audit") for pool in (sentences,foundation) for r in pool[k]}
 instructions={k:[] for k in ("train","dev","audit")};seen_questions=set();tydi_groups={};operation_ids={}
 assert sha(Path(a.instructions))=="d172f1868721f0c95e6b6e4565ecfae97cbbc26e952876ba8fd68bb25385fa54"
 for line in open(a.instructions,encoding="utf-8"):
  r=json.loads(line);q=normalized(r["question"])
  if q in blocked or q in seen_questions or not encode_dialog(tok,[(instruction_prompt(r),r["answer"])]):continue
  if r["kind"]=="tydi":
   group=qa_norm(r["title"])
   if group in tydi_groups and tydi_groups[group]!=r["split"]:raise ValueError("TyDi title split leak")
   tydi_groups[group]=r["split"]
  else:
   if r["id"] in operation_ids:raise ValueError("Duplicate operation source")
   operation_ids[r["id"]]=r["split"]
  seen_questions.add(q);instructions[r["split"]].append(r)
 assert sum(r["kind"]=="tydi" for r in instructions["train"])>=650 and sum(r["kind"]=="operation" for r in instructions["train"])>=5000
 # Quarantine both previous and new instruction evaluation prompts from any dialogue training.
 instr_held={normalized(r["question"]) for k in ("dev","audit") for r in instructions[k]}
 for k,ds in bins.items():
  bins[k]=[d for d in ds if not any(normalized(q) in sentence_held|instr_held or normalized(a) in sentence_held for q,a in d)]
 trainrows={k:[(z,last_only(tok,d) if len(d)>1 else None) for d in ds if (z:=encode_dialog(tok,d))] for k,ds in bins.items()}
 human_role=[r for d in bins["natural_human"] if (r:=role_lm_row(tok,d))]
 instruction_rows={k:[r for r in instructions["train"] if r["kind"]==k] for k in ("tydi","operation")}
 atomic_json(out/"instruction-counts.json",{split:{k:sum(r["kind"]==k for r in v) for k in ("tydi","operation")} for split,v in instructions.items()})
 atomic_json(out/"train-dialogues.json",bins)
 text=collections.defaultdict(list);removed=0
 # Filter long eval prompts from language text to prevent exact leakage; short common words
 # cannot be globally excluded, but held-out full question/answer pair is never inserted.
 probes={q for q in natural_held|blocked|instr_held if len(q)>=15}
 sentence_held_long={sentence_norm(q) for q in sentence_held if len(q)>=25}
 held_prefix=collections.defaultdict(list)
 for q in sentence_held_long:held_prefix[tuple(q.split()[:2])].append(q)
 def has_held_sentence(text):
  n=" "+sentence_norm(text)+" ";w=n.split()
  for i in range(len(w)-1):
   for q in held_prefix.get((w[i],w[i+1]),()):
    if " "+q+" " in n:return True
  return False
 with (prev/"effective-corpus.jsonl").open(encoding="utf-8") as f,(out/"effective-corpus.jsonl").open("w",encoding="utf-8") as dst:
  for line in f:
   d=json.loads(line)
   if d["split"]=="train":
    norm=normalized(d["text"])
    if any(q in norm for q in probes) or has_held_sentence(d["text"]):removed+=1;continue
   text[(d["v6_source_group"],d["split"])].append(d["text"]);dst.write(line)
 pools={k:FlexibleSpans(v,enc) for k,v in text.items()}
 oe=[pools[("old","validation")].batch(random.Random(740+i),4,128) for i in range(24)]
 ne=[pools[("fresh","validation")].batch(random.Random(741+i),4,128) for i in range(24)]
 de=[dialog_batch([x for d in VAL6+VAL8+VAL9 if (x:=encode_dialog(tok,d))],random.Random(861+i),4) for i in range(24)]
 dev_pairs=pair_rows(DEV_PAIR,189,1);audit_pairs=pair_rows(AUDIT_PAIR,190,1)
 def dev():
  return dict(swap_dev=swap_eval(m,tok,sw20["dev"][:24]),rubq_dev=rubq_eval(m,tok,rq["dev"],48),rubq_prose_dev=rubq_text_eval(m,rt["dev"]),rubq_followup_dev=rubq_followup_eval(m,tok,rq["dev"],12),foundation_dev=sentence_eval(m,tok,foundation["dev"],fs["dev"]),relevance_dev=prompt_pair_eval(m,relevance["dev"]),extended_dev=natural_eval(m,tok,ext["dev"]),natural_binding_dev=natural_binding_eval(m,tok,"dev"),binding_dev=binding_eval(m,tok,"dev"),weights_sha=model_hash(m),fresh_dev=evaluate(m,tok,DEV9),v8_dev=evaluate(m,tok,DEV8),v6_dev=evaluate(m,tok,DEV6),new20_dev=evaluate(m,tok,FRESH20_DEV),known=known_probes(m,tok),pair_dev=pair_eval(m,tok,dev_pairs),dialog_nll=score(m,de),old_text_nll=score(m,oe),fresh_text_nll=score(m,ne),natural_dev=natural_eval(m,tok,natural["dev"]),sentence_dev=sentence_eval(m,tok,sentences["dev"],ss["dev"]),instruction_dev=instruction_eval(m,tok,instructions["dev"]))
 def audit():
  return dict(**dev(),swap_audit=swap_eval(m,tok,sw20["audit"]),rubq_audit=rubq_eval(m,tok,rq["audit"],96),rubq_prose_audit=rubq_text_eval(m,rt["audit"]),rubq_followup_audit=rubq_followup_eval(m,tok,rq["audit"],24),foundation_audit=sentence_eval(m,tok,foundation["audit"],fs["audit"]),relevance_audit=prompt_pair_eval(m,relevance["audit"]),extended_audit=natural_eval(m,tok,ext["audit"]),natural_binding_audit=natural_binding_eval(m,tok,"audit"),binding_audit=binding_eval(m,tok,"audit"),fresh_audit=evaluate(m,tok,AUDIT9),v8_audit=evaluate(m,tok,AUDIT8),new20_audit=evaluate(m,tok,FRESH20_AUDIT),pair_audit=pair_eval(m,tok,audit_pairs),prior=full_eval(m,tok,de,oe,ne),natural_audit=natural_eval(m,tok,natural["audit"]),sentence_audit=sentence_eval(m,tok,sentences["audit"],ss["audit"]),instruction_audit=instruction_eval(m,tok,instructions["audit"],True))
 prior19_path=Path(a.v19_dir)/"report.json";assert sha(prior19_path)=="323d4d73212fdf86a4aaa944c4c747d2823015ef3cf1a71a0846983f0f991a9a";prior19=json.loads(prior19_path.read_text())
 ck=load_previous(prev/"lumina10-dialog-weights.pt",th,"dialog");m.load_state_dict(ck["weights"]);anchor.load_state_dict(ck["weights"]);assert model_hash(m)==V6_HASH;start_steps=ck["steps"];del ck
 anchor.eval();anchor.requires_grad_(False)
 base6=prior19["baseline_v6"]
 atomic_json(out/"baseline-v6.json",base6)
 ck=load_previous(prev/"candidate-dialog.pt",th,"dialog");m.load_state_dict(ck["weights"]);assert model_hash(m)==V11_HASH;start_steps=ck["steps"];del ck
 base11=prior19["baseline_v11"]
 atomic_json(out/"baseline-v11.json",base11)
 print("V22_BASELINE",json.dumps(dict(v6_instruction={k:{x:y for x,y in v.items() if x!="rows"} for k,v in base6["instruction_dev"].items()},v11_instruction={k:{x:y for x,y in v.items() if x!="rows"} for k,v in base11["instruction_dev"].items()}),ensure_ascii=False),flush=True)
 # V14 diagnostic is provenance-pinned by verified raw artifact and exact report tensor hash.
 prior14=json.loads(Path(a.v14_report).read_text())
 assert prior14["diagnostic_dev_step"]==8425 and prior14["added_steps"]==8425 and prior14["diagnostic"]["weights_sha"]=="1623a8a7e97092e336aade78d23c68554d8174a553bd2797c388374ab174e2a0"
 assert sha(Path(a.v14))=="10fa30de71bc3b2d207d9efc6c8774e537f44950db3e21f8bc77b9079c241e33"
 ck=load_previous(Path(a.v14),th,"dialog");m.load_state_dict(ck["weights"]);assert model_hash(m)==prior14["diagnostic"]["weights_sha"];start_steps=ck["steps"];del ck
 base14=prior19["baseline_v14"]
 atomic_json(out/"baseline-v14.json",base14)
 prior17=json.loads(Path(a.v17_report).read_text())
 assert prior17["diagnostic_dev_step"]==2000 and prior17["added_steps"]==2615 and prior17["diagnostic"]["weights_sha"]=="835978a1c99682e5f902f536650e8529edfe2efcc176c06447bbc430aa4a037f"
 assert sha(Path(a.v17))=="c51358aff9e77bdd14ee321dff57685005767d3aad577cebeb1058b52af40ab1"
 ck=load_previous(Path(a.v17),th,"dialog");m.load_state_dict(ck["weights"]);assert model_hash(m)==prior17["diagnostic"]["weights_sha"];start_steps=ck["steps"];del ck
 base17=prior19["baseline_v17"]
 prior20_path=Path(a.v20_report);assert sha(prior20_path)=="e70ec74ed05a2a6fd64a1a155a17a7f66c3fa0c118bc3696fed888f598a7fcdc";prior20=json.loads(prior20_path.read_text())
 prior21_path=Path(a.v21_report);assert sha(prior21_path)=="064e475087aca0f0679b0dae73ca6c35e09dd7b9a91c019923821e5d705fd01e";prior21=json.loads(prior21_path.read_text())
 choices={"v17":prior20["baseline_v17"],"v19":prior20["baseline_v19"],"v20":prior20["diagnostic"],"v21":prior21["diagnostic"]}
 def key(q):return (sum(q[k]["passed"] for k in ("fresh_dev","v8_dev","new20_dev")),q["fresh_dev"]["passed"],q["binding_dev"]["exact"],-q["extended_dev"]["dialog_nll"],q["v6_dev"]["passed"])
 selected_by_dev=max(choices,key=lambda k:key(choices[k]));assert selected_by_dev=="v19",{k:key(v) for k,v in choices.items()}
 atomic_json(out/"parent-development.json",{k:dict(frozen_dev_key=key(v),v6_dev=v["v6_dev"]["passed"],dialog_nll=v["dialog_nll"]) for k,v in choices.items()})
 atomic_json(out/"baseline-v17.json",base17)
 parent_path=Path(a.v19_dir)/"diagnostic-dev.pt";assert sha(parent_path)=="45227988648604742e91beb46ebd6ea8579bd4a8cec82bed994194fa8c45ca0e"
 parent_sha="cc4764e7fe48327b607f878195b0c309996e3cbf1770737c21261da5f87ad331";assert prior19["diagnostic"]["weights_sha"]==parent_sha
 ck=load_previous(parent_path,th,"dialog");m.load_state_dict(ck["weights"]);start_steps=ck["steps"];assert model_hash(m)==parent_sha;del ck
 parent_dev=dict(prior19["diagnostic"],swap_dev=swap_eval(m,tok,sw20["dev"][:24]));selected_parent="v19_diagnostic"
 atomic_json(out/"baseline-v19.json",parent_dev)
 print("V22_PARENT",json.dumps(dict(parent=selected_parent,sha=parent_sha,swap_dev={k:v for k,v in parent_dev["swap_dev"].items() if k!="rows"},rubq_dev=qa_breakdown(parent_dev["rubq_dev"])),ensure_ascii=False),flush=True)
 # All own weights only; paired contrast teaches source-conditioned selection, not runtime rules.
 parent_model=m;m=expand(parent_model);parity_report=parity(parent_model,m,tok);fhash=original_hash(m);assert fhash==parent_hash(parent_model)=="7895ad755c21c574030ca906764c1da50e601065d4e83c109b1d9626310c925a"
 del parent_model
 params=[z for z in m.parameters() if z.requires_grad];opt=torch.optim.AdamW(params,lr=1.0e-5)
 trainable=sum(z.numel() for z in params);assert trainable==9863680 and sum(z.numel() for z in m.parameters())==19969600
 atomic_json(out/"initial-logit-parity.json",dict(parent_sha=parent_sha,original_hash=fhash,original_parameters=10105920,grown_parameters=19969600,trainable=trainable,parity=parity_report))
 print("V22_INITIAL_EQUIVALENCE",json.dumps(dict(parent_sha=parent_sha,original_hash=fhash,original_parameters=10105920,grown_parameters=19969600,trainable=trainable,parity=parity_report),ensure_ascii=False),flush=True)
 projections=collections.Counter();min_projected_dot=0.;last_projection=None
 print("V22_FROZEN",json.dumps(dict(total=19969600,trainable=trainable,frozen_hash=fhash,dev_parent_scores={k:key(v) for k,v in choices.items()}),ensure_ascii=False),flush=True)
 oldweights={"address":15,"social":20,"identity":15,"context":10,"facts":13,"human":10,"uncertainty":8,"math":4,"new_followup":5}
 available={k:v for k,v in oldweights.items() if k in trainrows and trainrows[k]}
 def choose(k,prefer_last):
  rr=[]
  for _ in range(4):
   row,last=r.choice(trainrows[k]);rr.append(last if last and r.random()<prefer_last else row)
  return collate(rr)
 r=random.Random(1212);active=0;step=0;counts=collections.Counter();best=None;rank=None;curve=[];diagnostic_rank=None;diagnostic_step=None;last_eval=0.0
 pair_bag=[];human_bag=[];foundation_bag=[];rubq_text_bag=[];rubq_qa_bag=[];foundation_active=0.;foundation_steps=0;dialog_active=0.;dialog_steps=0;rubq_exposure=0;rubq_cap=len(rq["train"])*8;swap_exposure=0;swap_cap=0;rank_bag=[];swap_bag=[]
 def epoch_sample(pool,bag,n):
  out=[]
  while len(out)<n:
   if not bag:bag.extend(range(len(pool)));r.shuffle(bag)
   out.append(pool[bag.pop()])
  return out
 def meta():return dict(phase="dialog",steps=start_steps+step,tokens=sum(v for k,v in counts.items() if k not in ("human_rows","extended_rows")),tokenizer_sha256=th,source_v6_dialog_sha=V6_HASH,source_v11_dialog_sha=V11_HASH,source_v14_dialog_sha=prior14["diagnostic"]["weights_sha"],source_v17_dialog_sha=prior17["diagnostic"]["weights_sha"],source_parent=selected_parent,source_parent_sha=parent_sha,frozen_weights_sha=fhash,projection_conflicts=projections["conflicts"],actual_optimizer_seconds=active)
 while step<a.max_steps and active<a.min_seconds:
  # Keep a generous 40-minute reserve for final evaluation and archival; no optimizer past cutoff.
  if a.deadline_epoch and time.time()>=a.deadline_epoch-2400:break
  m.train();t=time.monotonic();opt.zero_grad(set_to_none=True)
  foundational=active<a.foundation_seconds
  for g in opt.param_groups:g["lr"]=(1.0e-5 if foundational else 8.0e-6)*(.6+.4*max(0.,1-active/max(1,a.min_seconds)))
  cycle=dialog_steps%20
  # Larger answer-only groundings and extraction tasks; keep grammar replay and V6 role anchor.
  human_exhausted=(counts["human_rows"]>=len(natural["train"])*25)
  ext_exhausted=(counts["extended_rows"]>=len(ext["train"])*28)
  # Primary objective changes; preservation gradients are computed every update.
  cycle=step%12
  if cycle in (0,3,6,9) and counts["extended_rows"]+3<=len(ext["train"])*8:
   rr=[z[1] if z[1] and r.random()<.66 else z[0] for z in epoch_sample(extended_train,human_bag,3)]
   x,y=collate(rr);l=answer_loss(m,x,y);cat="extended_human_sft"
  elif cycle in (1,5,8):
   rr=[]
   for _ in range(2):
    d1,d2,fam=binding_pair(r,"train",multi=(cycle!=1));rr.extend([encode_dialog(tok,d1),encode_dialog(tok,d2)])
   x,y=collate(rr);l=answer_loss(m,x,y);cat="random_binding_replay"
  elif cycle in (2,7):
   rr=[]
   for _ in range(4):
    rec=r.choice(instruction_rows["operation"]);rr.append(encode_dialog(tok,[(instruction_prompt(rec),rec["answer"])]))
   x,y=collate(rr);l=answer_loss(m,x,y);cat="operation_replay"
  elif cycle in (4,10) and rubq_exposure+3<=rubq_cap:
   l,x,y=qa_sft(m,tok,epoch_sample(rq["train"],rubq_qa_bag,3),r);cat="rubq_sft";rubq_exposure+=3
  elif cycle==11 and counts["human_rows"]+3<=len(natural["train"])*8:
   x,y,w=role_batch(human_role,r,3);l=role_loss(m,x,y,w);cat="human_role_lm"
  else:
   k=r.choices(list(available),weights=list(available.values()),k=1)[0];x,y=choose(k,.7);l=answer_loss(m,x,y);cat="target_dialog_"+k
  # Matched frozen V6 anchor plus neutral authentic sentence/prose replay; no evaluation records.
  ak=r.choices(list(available),weights=list(available.values()),k=1)[0];ax,ay=choose(ak,.65)
  keep=strong_anchor(m,anchor,ax,ay)
  if step%3==0:
   fx,fy=collate(epoch_sample(packed,foundation_bag,3));keep=.75*keep+.25*loss(m,fx,fy)
   counts["preserve_language"]+=int((fy!=PAD).sum())
  counts["preserve_v6"]+=int((ay!=PAD).sum())
  z=projected_update(m,opt,l,keep,params);last_projection=z
  projections["updates"]+=1;projections["conflicts"]+=int(z["conflict"]);projections["dot_sum"]+=z["raw_dot"];min_projected_dot=min(min_projected_dot,z["projected_dot"])
  delta=time.monotonic()-t;active+=delta;step+=1;counts[cat]+=int((y!=PAD).sum())
  if foundational:foundation_active+=delta;foundation_steps+=1
  else:dialog_active+=delta;dialog_steps+=1
  if foundational and active>=a.foundation_seconds:
   torch.save(dict(format="lumina-depth-v1",weights=m.state_dict(),config=m.config,phase="dialog",steps=start_steps+step,tokens=sum(v for k,v in counts.items() if k not in ("human_rows","extended_rows")),tokenizer_sha256=th,actual_optimizer_seconds=foundation_active,source_v17=prior17["diagnostic"]["weights_sha"],source_parent=selected_parent,source_parent_sha=parent_sha),out/"foundation-weights.tmp");(out/"foundation-weights.tmp").replace(out/"foundation-weights.pt")
   print("V22_FOUNDATION_DONE",json.dumps(dict(actual_optimizer_seconds=foundation_active,added_steps=foundation_steps,weights_sha=model_hash(m),fresh_foundation_nll=sentence_eval(m,tok,foundation["dev"],fs["dev"])["nll"])),flush=True)
  if cat=="human_role_lm":counts["human_rows"]+=3
  if cat in ("extended_human_sft","extended_human_role_lm"):counts["extended_rows"]+=3
  if step%100==0:print("V22 OPTIMIZER",step,"seconds",round(active,2),"loss",round(float(l.detach()),4),"projected_conflicts",projections["conflicts"],flush=True)
  if (active-last_eval>=900) or active>=a.min_seconds or step>=a.max_steps or (a.deadline_epoch and time.time()>=a.deadline_epoch-2500) or a.smoke:
   last_eval=active;assert original_hash(m)==fhash;now=dev();pd=now["pair_dev"]
   checks=dict(frozen_preserved=original_hash(m)==fhash,dialogue_gain=sum(now[k]["passed"] for k in ("fresh_dev","v8_dev","new20_dev"))>sum(parent_dev[k]["passed"] for k in ("fresh_dev","v8_dev","new20_dev")) or now["extended_dev"]["dialog_nll"]<=parent_dev["extended_dev"]["dialog_nll"]-.04,rubq_gain=now["rubq_dev"]["exact"]>=parent_dev["rubq_dev"]["exact"] and now["rubq_dev"]["f1"]>=parent_dev["rubq_dev"]["f1"]-.02,prose_preserve=now["rubq_prose_dev"]["nll"]<=parent_dev["rubq_prose_dev"]["nll"]+.05,instruction_gain=now["extended_dev"]["dialog_nll"]<=base17["extended_dev"]["dialog_nll"]+.05 and now["foundation_dev"]["nll"]<base17["foundation_dev"]["nll"]-.02 and now["binding_dev"]["exact"]>=base14["binding_dev"]["exact"]-2 and now["instruction_dev"]["operation"]["f1"]>=base14["instruction_dev"]["operation"]["f1"]-.03,grammar_preserve=now["sentence_dev"]["nll"]<=base14["sentence_dev"]["nll"]+.10,human_nonregress=now["natural_dev"]["dialog_nll"]<=base6["natural_dev"]["dialog_nll"]+.08,
      preserve_v6=devset(base6["v6_dev"])<=devset(now["v6_dev"]),preserve_known=known_set(base6["known"])<=known_set(now["known"]),
      v9_no_regress=now["fresh_dev"]["passed"]>=base6["fresh_dev"]["passed"],v8_no_regress=now["v8_dev"]["passed"]>=base6["v8_dev"]["passed"],
      pair_floor=pd["correct_rankings"]>=base6["pair_dev"]["correct_rankings"],new20_floor=now["new20_dev"]["passed"]>=base6["new20_dev"]["passed"],
      dialog=now["dialog_nll"]<=base6["dialog_nll"]+.12,old_text=now["old_text_nll"]<=base6["old_text_nll"]+.15,fresh_text=now["fresh_text_nll"]<=base6["fresh_text_nll"]+.15)
   now.update(step=step,actual_optimizer_seconds=active,eligible=all(checks.values()),checks=checks);curve.append(now)
   atomic_json(out/"intermediate.json",curve);print("V22_DEV",json.dumps(dict(step=step,actual_optimizer_seconds=active,eligible=now["eligible"],checks=checks,instruction={k:{x:y for x,y in v.items() if x!="rows"} for k,v in now["instruction_dev"].items()},sentence_nll=now["sentence_dev"]["nll"]),ensure_ascii=False),flush=True)
   grown_checkpoint(out/"last-dialog.pt",m,opt,meta())
   key=(now["fresh_dev"]["passed"]+now["v8_dev"]["passed"]+now["new20_dev"]["passed"],now["swap_dev"]["both_exact"],now["swap_dev"]["both_rank"],now["rubq_dev"]["exact"],now["rubq_dev"]["f1"],-now["extended_dev"]["dialog_nll"],-now["foundation_dev"]["nll"],now["natural_binding_dev"]["lexical_pass"],now["binding_dev"]["exact"],now["v6_dev"]["passed"],sum(now["instruction_dev"][k]["f1"] for k in ("tydi","operation")),-now["sentence_dev"]["nll"],-now["natural_dev"]["dialog_nll"])
   diag=(sum(checks.values()),*key)
   if diagnostic_rank is None or diag>diagnostic_rank:
    diagnostic_rank=diag;diagnostic_step=step;grown_checkpoint(out/"diagnostic-dev.pt",m,opt,meta())
   if now["eligible"] and (rank is None or key>rank):
    rank=key;best=step;grown_checkpoint(out/"candidate-dialog.pt",m,opt,meta())
   if a.smoke:break
 candidate=None;diagnostic=None;checks=None;decision="V6 retained: V22 has no eligible development checkpoint"
 if not a.smoke:
  parent_dev["swap_audit"]=prior21["baseline_v19"]["swap_audit"];atomic_json(out/"baseline-v19.json",parent_dev)
  def suite(rec):
   p=rec["prior"];v5=p["prior_safety"];v4=v5["prior_safety"];old=v4["old_safety"]
   return dict(v6=p["fresh_audit"]["passed"],v5=v5["fresh_audit"]["passed"],v4=v4["fresh_audit"]["passed"],frozen=old["frozen"]["passed"],original=old["original"]["passed"])
  if diagnostic_step:
   ck=grown_load(out/"diagnostic-dev.pt",th);m.load_state_dict(ck["weights"]);del ck;diagnostic=audit()
  if best:
   ck=grown_load(out/"candidate-dialog.pt",th);m.load_state_dict(ck["weights"]);candidate=diagnostic if best==diagnostic_step and diagnostic is not None else audit()
   s6,sn=map(suite,[base6,candidate]);checks={k:sn[k]>=s6[k] for k in sn}
   checks.update(frozen_preserved=original_hash(m)==fhash,rubq_audit_gain=candidate["rubq_audit"]["exact"]>=parent_dev["rubq_audit"]["exact"] and candidate["rubq_audit"]["f1"]>=parent_dev["rubq_audit"]["f1"]-.01,prose_preserve=candidate["rubq_prose_audit"]["nll"]<=base17["rubq_prose_audit"]["nll"]+.05,instruction_gain=candidate["extended_audit"]["dialog_nll"]<=base17["extended_audit"]["dialog_nll"]+.05 and candidate["foundation_audit"]["nll"]<base17["foundation_audit"]["nll"]-.02 and candidate["binding_audit"]["exact"]>=base14["binding_audit"]["exact"]-4 and candidate["binding_audit"]["multi_exact"]>=base14["binding_audit"]["multi_exact"]-2 and candidate["instruction_audit"]["operation"]["f1"]>=base14["instruction_audit"]["operation"]["f1"]-.03,grammar_preserve=candidate["sentence_audit"]["nll"]<=base14["sentence_audit"]["nll"]+.10,human_nonregress=candidate["natural_audit"]["dialog_nll"]<=base6["natural_audit"]["dialog_nll"]+.08,
    new_free_gain=sum(candidate[k]["passed"] for k in ("fresh_audit","v8_audit","new20_audit"))>max(sum(base6[k]["passed"] for k in ("fresh_audit","v8_audit","new20_audit")),sum(parent_dev[k]["passed"] for k in ("fresh_audit","v8_audit","new20_audit"))),
    all_free_nonregress=all(candidate[k]["passed"]>=max(base6[k]["passed"],parent_dev[k]["passed"]) for k in ("fresh_audit","v8_audit","new20_audit")),
    pair_preserve=candidate["pair_audit"]["correct_rankings"]>=base6["pair_audit"]["correct_rankings"],
    preserve_v6_audit_examples=devset(base6["prior"]["fresh_audit"])<=devset(candidate["prior"]["fresh_audit"]),actual_target=active>=a.min_seconds)
   decision="V6 retained: V22 final audit rejected candidate"
   if all(checks.values()):
    torch.save({k:v for k,v in ck.items() if k!="optimizer"},out/"candidate-grown-weights.pt");decision="V6 retained: V22 experimental larger candidate may be reviewed manually; not serving compatible; no deployment"
 assert original_hash(m)==fhash
 report=dict(model="Own Lumina V22 function-preserving depth growth: original tensors frozen, new residual blocks optimized",parent_parameters=10105920,initial_logit_parity=parity_report,original_weights_sha=fhash,frozen_weights_sha=fhash,frozen_preserved=True,projection_updates=projections["updates"],projection_conflicts=projections["conflicts"],projection_raw_dot_mean=projections["dot_sum"]/max(1,projections["updates"]),projection_min_post_dot=min_projected_dot,source_parent=selected_parent,source_parent_sha=parent_sha,rubq_row_exposures=rubq_exposure,rubq_exposure_cap=rubq_cap,swap_exposures=swap_exposure,swap_cap=swap_cap,swap_rows={k:len(v) for k,v in sw20.items()},rubq_counts={k:len(v) for k,v in rq.items()},rubq_qa_sha=sha(Path(a.rubq_qa)),rubq_prose_sha=sha(Path(a.rubq_prose)),parameters=19969600,trainable_parameters=trainable,source_v6=V6_HASH,source_v11=V11_HASH,source_v14=prior14["diagnostic"]["weights_sha"],source_v17=prior17["diagnostic"]["weights_sha"],foundation_optimizer_seconds=foundation_active,foundation_updates=foundation_steps,dialog_optimizer_seconds=dialog_active,dialog_updates=dialog_steps,foundation_rows={k:len(v) for k,v in fs.items()},foundation_source_sha256=sha(Path(a.foundation)),actual_optimizer_seconds=active,actual_optimizer_minutes=active/60,added_steps=step,token_counts={k:v for k,v in counts.items() if k not in ("human_rows","extended_rows")},human_row_exposures=counts["human_rows"],human_exposure_cap=len(natural["train"])*8,extended_row_exposures=counts["extended_rows"],extended_exposure_cap=len(ext["train"])*8,extended_tree_counts={k:len(v) for k,v in ext.items()},extended_sha256=sha(Path(a.extended)),relevance_counts={k:len(v) for k,v in relevance.items()},bins={k:len(v) for k,v in bins.items()},human_tree_counts={k:len(v) for k,v in natural.items()},natural_source_sha256=sha(Path(a.natural)),sentence_source_sha256=sha(Path(a.sentences)),sentence_counts={k:len(v) for k,v in ss.items()},instruction_source_sha256=sha(Path(a.instructions)),instruction_counts={split:{k:sum(r["kind"]==k for r in v) for k in ("tydi","operation")} for split,v in instructions.items()},removed_text_records=removed,selected_dev_step=best,diagnostic_dev_step=diagnostic_step,baseline_v6=base6,baseline_v11=base11,baseline_v14=base14,baseline_v17=base17,baseline_v19=parent_dev,candidate=candidate,diagnostic=diagnostic,final_gate=checks,decision=decision,serving_file_sha=sha(out/"lumina10-dialog-weights.pt"),smoke=a.smoke)
 atomic_json(out/"report.json",report)
 def summary(r):
  if not r:return None
  return dict(swap_audit={k:v for k,v in r.get("swap_audit",{}).items() if k!="rows"},rubq_answer_types=qa_breakdown(r["rubq_audit"]) if r.get("rubq_audit") else {},rubq_audit={k:v for k,v in r.get("rubq_audit",{}).items() if k!="rows"},rubq_prose_audit=r.get("rubq_prose_audit"),rubq_followup_audit={k:v for k,v in r.get("rubq_followup_audit",{}).items() if k!="rows"},foundation_audit={k:v for k,v in r.get("foundation_audit",{}).items() if k!="examples"},relevance_audit={k:v for k,v in r.get("relevance_audit",{}).items() if k!="rows"},extended_audit={k:v for k,v in r.get("extended_audit",{}).items() if k!="rows"},natural_binding_audit={k:v for k,v in r.get("natural_binding_audit",{}).items() if k!="rows"},binding_audit={k:v for k,v in r.get("binding_audit",{}).items() if k!="rows"},free={k:r[k]["passed"] for k in ("fresh_dev","fresh_audit","v8_audit","new20_audit","v6_dev") if k in r},pair_audit=r.get("pair_audit",{}).get("correct_rankings"),sentence_audit=r.get("sentence_audit",{}).get("nll"),natural_audit=r.get("natural_audit",{}).get("dialog_nll"),instruction_audit={k:{x:y for x,y in v.items() if x!="rows"} for k,v in r.get("instruction_audit",{}).items()})
 print("V22_FINAL_SUMMARY",json.dumps(dict(parameters=19969600,parent_parameters=10105920,initial_logit_parity=parity_report,frozen_weights_sha=fhash,frozen_preserved=True,trainable_parameters=trainable,projection_updates=projections["updates"],projection_conflicts=projections["conflicts"],projection_min_post_dot=min_projected_dot,source_parent=selected_parent,source_parent_sha=parent_sha,rubq_counts={k:len(v) for k,v in rq.items()},actual_optimizer_minutes=active/60,added_steps=step,foundation_optimizer_seconds=foundation_active,foundation_updates=foundation_steps,dialog_optimizer_seconds=dialog_active,dialog_updates=dialog_steps,foundation_rows={k:len(v) for k,v in fs.items()},selected_dev_step=best,diagnostic_dev_step=diagnostic_step,decision=decision,final_gate=checks,baseline_v6=summary(base6),baseline_v11=summary(base11),baseline_v14=summary(base14),baseline_v17=summary(base17),baseline_v19=summary(parent_dev),candidate=summary(candidate),diagnostic=summary(diagnostic)),ensure_ascii=False),flush=True)
if __name__=="__main__":main()




