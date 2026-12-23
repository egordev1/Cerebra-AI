"""Pinned RuBQ 2.0 data: work/entity-disjoint QA and prose, provenance retained.
Do not score as canonical RuBQ benchmark: both source splits partitioned independently here.
"""
import argparse,collections,hashlib,json,re,zipfile,unicodedata,random
from pathlib import Path
from .v9_data import reserved
from .heldout import normalized
PINS={"RuBQ_2.0_dev.json":"6cd20dcfad3404736691c5dcee271d19f579b6c5755a1aad4c4de644bc9dfd05","RuBQ_2.0_test.json":"63d9e32a1bdefb2de713a9ccf3a0f9f0a4a48f2fdddd35b3908d6846b63dc85b","RuBQ_2.0_paragraphs.json":"f91c2fd1d688b1d9f0f89f33c61d678c834e4e52ed9e1324bb76477374c5a6ab"}
REV="fade3eae6a4807c35b19cfce20dfa805fc8c0cdf"
def sha(p):
 with open(p,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def words(x):return re.findall(r"[а-яёa-z0-9]+",x.casefold().replace("ё","е"))
def safe(x):
 return not re.search(r"(?i)\b(?:убийств\w*|самоубий\w*|изнасил\w*|порно\w*|наркот\w*|террор\w*|оружи\w*|взрывчат\w*|расстрел\w*|секс\w*|пытк\w*|бомб\w*|ракет\w*|пистолет\w*|автомат\w*)\b|https?://|\S+@\S+|\+\d[\d ()-]{8,}|\{\{",x)
def clean(x):return " ".join(unicodedata.normalize("NFKC",x).split())
def fingerprint(w):
 return {" ".join(w[i:i+12]) for i in range(0,len(w)-11,12)}
def source(work,uid):return dict(source_dataset="RuBQ 2.0",source_revision=REV,source_paragraph_uid=uid,source_url=f"https://ru.wikipedia.org/?curid={work}",authors=f"https://ru.wikipedia.org/w/index.php?curid={work}&action=history",license="CC BY-SA 4.0",article_revision="unknown in source snapshot")
def main():
 p=argparse.ArgumentParser();p.add_argument("--source",required=True);p.add_argument("--v18",required=True);p.add_argument("--out",required=True);a=p.parse_args()
 src=Path(a.source);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 for name,d in PINS.items():assert sha(src/name)==d,name
 oldq={normalized(q) for q in reserved()};oldfp=set();oldtexts=set()
 with zipfile.ZipFile(a.v18) as z:
  for name in ("train-dialogues.json","human-source-filtered.json","human-extended-filtered.json"):
   o=json.loads(z.read(name))
   for k,v in o.items():
    for rr in v:
     for q,ans in (rr["dialog"] if isinstance(rr,dict) else rr):
      oldq.add(normalized(q));oldtexts.add(normalized(ans))
  for l in z.read("instruction-v12.jsonl").splitlines():
   r=json.loads(l);oldq.add(normalized(r["question"]));oldfp.update(fingerprint(words(r.get("context",""))))
  with z.open("effective-corpus.jsonl") as f:
   for l in f:
    r=json.loads(l);oldfp.update(fingerprint(words(r["text"])))
 # Article-wide quarantine: any shared 12 consecutive normalized words that match old corpus fingerprint.
 # This is conservative near-duplicate screening, not a proof of never-seen knowledge.
 paragraphs=json.load(open(src/"RuBQ_2.0_paragraphs.json",encoding="utf-8"))
 rejected=set();pr={}
 for r in paragraphs:
  w=words(r["text"])
  if any(" ".join(w[i:i+12]) in oldfp for i in range(len(w)-11)):rejected.add(r["ru_wiki_pageid"])
 for r in paragraphs:
  t=clean(r["text"]);w=words(t);page=r["ru_wiki_pageid"]
  if page in rejected or len(t)<90 or len(t)>5000 or len(w)<15 or sum(bool(re.search("[а-яё]",q)) for q in w)<len(w)*.65 or not safe(t):continue
  pr[r["uid"]]=dict(uid=r["uid"],work=str(page),text=t)
 qa=[];seen=set();qseen=set();union={}
 def root(x):
  union.setdefault(x,x)
  while union[x]!=x:union[x]=union[union[x]];x=union[x]
  return x
 def join(x,y):
  x,y=root(x),root(y)
  if x!=y:union[max(x,y)]=min(x,y)
 for name in ("RuBQ_2.0_dev.json","RuBQ_2.0_test.json"):
  for r in json.load(open(src/name,encoding="utf-8")):
   q=clean(r["question_text"]);ans=clean(r["answer_text"]);qn=normalized(q)
   if qn in oldq or qn in qseen or not (4<=len(words(q))<=25 and 1<=len(words(ans))<=7 and len(ans)<=85) or not safe(q+" "+ans) or len(r["answers"])!=1:continue
   candidates=[]
   for uid in r["paragraphs_uids"]["with_answer"]:
    p=pr.get(uid)
    if not p:continue
    match=re.search(r"(?<!\w)"+re.escape(ans)+r"(?!\w)",p["text"],re.I)
    if not match:continue
    # True extractive context kept verbatim; clip only at complete sentences if needed.
    t=p["text"]
    if len(t)>1000:
     ss=re.split(r"(?<=[.!?])\s+",t);part=next((x for x in ss if ans.casefold() in x.casefold()),"")
     if not part or len(part)>1000:continue
     t=part
    if len(t)<90:continue
    candidates.append((len(t),uid,t,p["work"]))
   if not candidates:continue
   _,uid,t,work=min(candidates)
   if (work,qn,normalized(ans)) in seen:continue
   seen.add((work,qn,normalized(ans)));qseen.add(qn)
   for e in r.get("question_uris",[]):join("P"+work,"E"+e)
   qa.append(dict(id="rubq:"+str(r["uid"]),work=work,question=q,context=t,answer=ans,original_source_split=name,**source(work,uid)))
 # All questions sharing page or subject entity grouped; language docs inherit work split.
 groups=collections.defaultdict(list)
 for r in qa:groups[root("P"+r["work"])].append(r)
 rng=random.Random(1903);keys=sorted(groups);rng.shuffle(keys);target=max(30,round(len(qa)*.12));count=collections.Counter();worksplit={}
 for key in keys:
  s="dev" if count["dev"]<target else "audit" if count["audit"]<target else "train"
  for r in groups[key]:
   r["split"]=s;worksplit[r["work"]]=s;count[s]+=1
 docs=[];seen=set();bywork=collections.Counter();bytes_=collections.Counter()
 uids=sorted(pr);rng.shuffle(uids)
 for uid in uids:
  p=pr[uid];w=p["work"];t=p["text"];n=normalized(t)
  if n in seen or bywork[w]>=12:continue
  s=worksplit.get(w)
  if not s:
   h=int(hashlib.sha256(("v19-work:"+w).encode()).hexdigest()[:8],16)%100
   s="dev" if h<10 else "audit" if h<20 else "train"
  # Bound output/prose breadth; article split fixed and all selected pages disjoint.
  if bytes_[s]>({"train":10_000_000,"dev":700_000,"audit":700_000}[s]):continue
  seen.add(n);bywork[w]+=1;bytes_[s]+=len(t.encode())
  docs.append(dict(id="rubq-text:"+str(uid),work=w,text=t,split=s,**source(w,uid)))
 sets={s:{r["work"] for r in docs+qa if r["split"]==s} for s in ("train","dev","audit")}
 assert all(not sets[a]&sets[b] for a,b in (("train","dev"),("train","audit"),("dev","audit")))
 assert count["train"]>=250 and min(count["dev"],count["audit"])>=25,count
 for name,data in (("qa-v19.jsonl",qa),("prose-v19.jsonl",docs)):
  with open(out/name,"w",encoding="utf-8") as f:
   for r in sorted(data,key=lambda x:(x["split"],x["id"])):f.write(json.dumps(r,ensure_ascii=False)+"\n")
 report=dict(revision=REV,pins=PINS,source_license="CC BY-SA 4.0, RuBQ upstream repository",qa_counts=dict(count),prose_counts=dict(collections.Counter(r["split"] for r in docs)),prose_bytes=dict(bytes_),groups={s:len(v) for s,v in sets.items()},prior_overlap_rejected_works=len(rejected),old_fingerprints=len(oldfp),qa_sha256=sha(out/"qa-v19.jsonl"),prose_sha256=sha(out/"prose-v19.jsonl"),split_policy="custom page+subject group split; not official RuBQ evaluation; old sampled 12-word fingerprint article exclusion")
 (out/"dataset-v19.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8");print(json.dumps(report,ensure_ascii=False),flush=True)
if __name__=="__main__":main()

