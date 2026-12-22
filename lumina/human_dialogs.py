import gzip,json,re,hashlib
from pathlib import Path
DATA_URL='https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/a4992e1595393714c9e6c567b1ed645bbf7d00ee/2023-04-12_oasst_ready.messages.jsonl.gz'
DATA_SHA='286a6e9a5a413b3272ae9c0b5a20d327983dea1c24342ae28cb244a6da65185c'

bad=re.compile(r'\b(убийств\w*|убить|взорва\w*|бомб\w*|оружи\w*|ракет\w*|пистолет\w*|яд\w*|суицид\w*|самоубий\w*|наркот\w*|героин\w*|кокаин\w*|порно\w*|секс\w*|насили\w*|хакинг\w*|взлом\w*|украсть|нацист\w*|террор\w*|президен\w*|войн\w*|эрот\w*|метамфет\w*|парол\w*|токен доступа)\b',re.I)
safe_topic=re.compile(r'\b(математ\w*|числ\w*|физик\w*|оптик\w*|космос\w*|программ\w*|python|unity|компьютер\w*|язык\w*|книг\w*|музык\w*|искусств\w*|игр\w*|обучен\w*|учеб\w*|учить|учиться|наук\w*|растен\w*|природ\w*|погод\w*|фильм\w*|привет\w*|диалог\w*|общат\w*|разговор\w*|алгорит\w*|памят\w*|текст\w*|планет\w*|рисова\w*|урок\w*|слов\w*|задани\w*|задач\w*|формул\w*|географ\w*)\b',re.I)
def ok(x):
 if not (x.get('lang')=='ru' and x.get('review_result') is True and not x.get('deleted') and x.get('synthetic') is False):return False
 labs=x.get('labels') or {}
 for name in ['spam','lang_mismatch','pii','not_appropriate','hate_speech','sexual_content','toxicity','violence']:
  if (labs.get(name) or {}).get('value',0)>0:return False
 d=x.get('detoxify') or {}
 if any(float(d.get(k,0))>0.08 for k in ['toxicity','severe_toxicity','obscene','identity_attack','threat','sexual_explicit']):return False
 s=x.get('text','').strip()
 if not s or bad.search(s) or re.search(r'https?://|\b[^\s]+@[^\s]+\.[^\s]+\b|\+?\d[\d ()-]{10,}\d',s):return False
 return True
def build_human(path,manifest):
 src=Path(path)
 h=hashlib.sha256(src.read_bytes()).hexdigest()
 if h!=DATA_SHA:raise ValueError('Public human dialogue dataset checksum mismatch')
 with gzip.open(src,'rt') as f: rows={x['message_id']:x for line in f if (x:=json.loads(line)).get('lang')=='ru'}
 pairs=[]
 for a in rows.values():
  if a.get('role')!='assistant' or a.get('rank') not in [0,1] or not ok(a):continue
  q=rows.get(a.get('parent_id'))
  if not q or q.get('role')!='prompter' or not ok(q):continue
  qtext=q['text'].strip();atext=a['text'].strip()
  if len(qtext.encode())>350:continue
  if not safe_topic.search(qtext+' '+atext):continue
  if len(atext.encode())>850:
   paragraphs=re.split(r'(?<=[.!?])\s+',atext)
   short=''
   for sent in paragraphs:
    if len((short+' '+sent).strip().encode())>850:break
    short=(short+' '+sent).strip()
   atext=short
   if len(atext.encode())<20:continue
  if len(qtext.encode())+len(atext.encode())+3>1024:continue
  if len(atext.encode())<20:continue
  pairs.append((q['message_tree_id'],q['message_id'],a['message_id'],qtext,atext))
 train=[];val=[];records=[]
 for tree,qid,aid,q,a in pairs:
  split='validation' if int(hashlib.sha256(tree.encode()).hexdigest()[:8],16)%10==0 else 'train'
  dest=val if split=='validation' else train
  dest.append([(q,a)])
  records.append(dict(tree=tree,question_id=qid,answer_id=aid,split=split))
 Path(manifest).write_text(json.dumps(dict(source=DATA_URL,sha256=DATA_SHA,license='Apache-2.0',human_annotated=True,records=records),ensure_ascii=False),encoding='utf-8')
 print('Human dialogue pairs',len(train),'heldout',len(val),flush=True)
 return train,val

