"""V18 foundational Russian expansion: new neutral Tatoeba sentences only.
Original data CC BY 2.0 FR, exact pinned mirror; preserve source IDs.
No existing selected family or exact heldout prompts reused in the new pool.
"""
import argparse,collections,hashlib,json,re
from pathlib import Path
import pyarrow.parquet as pq
from .prepare_tatoeba import PIN,SAFE,BAD,norm,sha
def prepare(source,prior,blocked_file,natural,extended,instructions):
 assert sha(source)==PIN
 prior_rows=[json.loads(line) for line in open(prior,encoding="utf-8")]
 prior_ids={x["id"] for x in prior_rows};prior_text={norm(x["text"]) for x in prior_rows}
 excluded_groups={" ".join(norm(x["text"]).split()[:4]) for x in prior_rows}
 blocked={norm(x) for x in json.load(open(blocked_file))}
 for path in (natural,extended):
  for r in json.load(open(path,encoding="utf-8")):
   if r["split"]!="train":
    for q,a in r["dialog"]:blocked.update((norm(q),norm(a)))
 for line in open(instructions,encoding="utf-8"):
  r=json.loads(line)
  if r["split"]!="train":blocked.update((norm(r["question"]),norm(r["answer"])))
 from .v9_data import reserved
 blocked.update(norm(x) for x in reserved())
 excluded_groups.update(" ".join(x.split()[:4]) for x in blocked if len(x.split())>=4)
 seen=set(prior_text);rows=[];counts=collections.Counter()
 pf=pq.ParquetFile(source)
 for batch in pf.iter_batches(batch_size=65536,columns=["id","lang","text"]):
  for row in batch.to_pylist():
   if row["lang"]!="rus":continue
   counts["rus"]+=1;s=row["text"].strip()
   if int(row["id"]) in prior_ids or not 25<=len(s)<=160 or not re.fullmatch(r"[А-Яа-яЁё ,.!?;:—–\-«»…()]+",s) or not re.search(r"[.!?…]$",s):continue
   if re.search(r"[А-ЯЁ]",s[1:]) or not SAFE.search(s) or BAD.search(s):continue
   if re.match(r"^(Том|Мэри|Джон|Алиса|Мэрилин|Джек|Боб|Анна|Мария|Иван|Пётр|Петр|Алексей|Александр|Николай|Сергей|Елена|Ольга|Наташа|Катя|Миша|Даша|Саша|Вася|Петя|Маша|Джейн|Кейт|Джеймс|Майкл|Дэвид|Роберт|Билл|Мэтью|Томас)\b",s) or s.count("!")>1 or s.count("?")>1:continue
   words=norm(s).split()
   if not 5<=len(words)<=22 or len(set(words))<max(4,len(words)*.55):continue
   n=" ".join(words);group=" ".join(words[:4])
   if n in seen or n in blocked or group in excluded_groups:continue
   seen.add(n)
   rank=int(hashlib.sha256(("lumina-v18-row:"+str(row["id"])).encode()).hexdigest(),16)
   splitval=int(hashlib.sha256(("lumina-v11-group:"+group).encode()).hexdigest()[:8],16)%100
   split="audit" if splitval<5 else "dev" if splitval<10 else "train"
   rows.append((split,rank,group,int(row["id"]),s))
 counts["filtered_new"]=len(rows)
 limits={"train":100000,"dev":1200,"audit":1200};chosen=[];group_counts=collections.Counter()
 for split,limit in limits.items():
  rr=0
  for x in sorted((x for x in rows if x[0]==split),key=lambda x:x[1]):
   key=(split,x[2])
   if group_counts[key]>=(2 if split=="train" else 1):continue
   group_counts[key]+=1;chosen.append(x);rr+=1
   if rr>=limit:break
  counts[split]=rr
 assert counts["train"]>=60000 and counts["dev"]>=700 and counts["audit"]>=700,counts
 sets={k:{x[2] for x in chosen if x[0]==k} for k in limits}
 assert not (sets["train"]&sets["dev"] or sets["train"]&sets["audit"] or sets["dev"]&sets["audit"] or excluded_groups&set.union(*sets.values()))
 return chosen,dict(counts)
def main():
 a=argparse.ArgumentParser()
 for k in ("source","prior","blocked","natural","extended","instructions","out"):a.add_argument("--"+k,required=True)
 x=a.parse_args();rows,counts=prepare(x.source,x.prior,x.blocked,x.natural,x.extended,x.instructions)
 out=Path(x.out);out.mkdir(parents=True,exist_ok=True);dest=out/"tatoeba-foundation.jsonl"
 with dest.open("w",encoding="utf-8") as f:
  for split,rank,group,sid,s in rows:f.write(json.dumps(dict(id=sid,text=s,split=split,source_url=f"https://tatoeba.org/en/sentences/show/{sid}",license="CC BY 2.0 FR"),ensure_ascii=False,separators=(",",":"))+"\n")
 report=dict(source="Tatoeba contributors, CC BY 2.0 FR",source_url="https://tatoeba.org/en/downloads",mirror="https://huggingface.co/datasets/vpermilp/tatoeba-sentences",mirror_revision="d55076aef5d04c4fc007b87bdc37a52a0b57ee50",source_sha256=PIN,selection_sha256=sha(dest),prior_sha256=sha(x.prior),counts=counts,method="Strict V11 topical/privacy filter, zero old selected ID/text/prefix overlaps, exact protected heldout questions/answers excluded, original split function, max 2 train rows per prefix, max 1 dev/audit. Automated filter, not comprehensive manual review.")
 (out/"foundation-manifest.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
 print("V18_FOUNDATION_POOL",json.dumps(report,ensure_ascii=False))
if __name__=="__main__":main()
