"""Bounded extra Russian-language pretraining corpus, pinned public text only.

Build after corpus.py, with --previous the expanded corpus. No external
model, scraped user chat, execution of source instructions or mutable links.
The source archive is verified in full before it is read; only excerpts are
written to the separate output. Do not commit the downloaded archive.
"""
import argparse
import gzip
import hashlib
import heapq
import html
import json
import os
from pathlib import Path
import re
import tempfile
import time
import urllib.request
from urllib.parse import urlparse

WIKI_REV="8645d9e3f1bf932d17c5f58e496b2e61975708c7"
WIKI_FILE="data/articles.jsonl.gz"
WIKI_SHA="c51f9b6bee4c85f25ffb861060f52490a9276bae289d2aa2db7e0d10e2dda950"
WIKI_SIZE=409970311
WIKI_URL=f"https://huggingface.co/datasets/TopicNet/RuWiki-Good-2026/resolve/{WIKI_REV}/{WIKI_FILE}"
MDN_REV="dbcc6ead4dad7c847036180b1eb67c9c3abc75db"
LICENSE="CC BY-SA 4.0"
LICENSE_URL="https://creativecommons.org/licenses/by-sa/4.0/"
UA="CerebraLuminaResearch/0.3 (https://github.com/egordev1/Cerebra-AI)"
MDN_PATHS=[
 "web/javascript/guide/index.md","web/javascript/guide/grammar_and_types/index.md",
 "web/javascript/guide/control_flow_and_error_handling/index.md","web/javascript/guide/loops_and_iteration/index.md",
 "web/javascript/guide/functions/index.md","web/javascript/guide/expressions_and_operators/index.md",
 "web/javascript/guide/numbers_and_strings/index.md","web/javascript/guide/indexed_collections/index.md",
 "web/javascript/guide/keyed_collections/index.md","web/javascript/guide/working_with_objects/index.md",
 "web/javascript/guide/details_of_the_object_model/index.md","web/javascript/guide/using_promises/index.md",
 "web/html/index.md","web/css/index.md","glossary/html/index.md","glossary/css/index.md",
 "glossary/javascript/index.md","glossary/http/index.md","glossary/url/index.md","glossary/browser/index.md",
]
APPROVED=re.compile(r"математик|геометри|арифметик|алгебр|вычислен|численн|физик|механик|оптик|астроном|космолог|зв[её]зд|планет|геолог|минерал|географ|климат|метеоролог|океан|ботаник|растени|гриб|экологи|биолог|зоолог|птиц|насеком|архитектур|городское планирован|градостро|искусств|живопис|скульптур|музык|театрал|литературн.*жанр|грамматик|лингвист|алфавит|языкознани|информатик|программирован|компьютер|алгоритм|операционн.*систем|электроник|электротехник|вычислительн|деревообработ|керамик|ткачеств|транспорт|железн.*дорог|прикладн.*наук",re.I)
DENY=re.compile(r"военн|вооруж|оруж|боеприпас|артиллер|ракетн.*(комплекс|оруж)|террор|экстрем|нацист|фашист|геноцид|пытк|самоубий|суицид|самоповреж|сексуаль|порног|изнасил|проститу|эротик|наркот|психотроп|отрав|ядовит|взрывчат|гранат[аы]|детонатор|боев.*(техник|дрон)|взлом|фишинг|вредонос|краж|убий|каннибал|медицин|диагноз|лечени|фармацевт|смертн|расист|ненавист|политик|религиозн.*конфликт|биограф|персоналии|родивш|умерш|лауреаты|депутат|преступ|тюрем|персональн.*данн|домашний адрес|игнорируй предыдущ|ignore previous|system prompt|выполни команду",re.I)
PII=re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b|\b(?:\+7|8)[ -]?\(?\d{3}\)?[ -]?\d{3}[ -]?\d{2}[ -]?\d{2}\b",re.I)
CYR=re.compile(r"[а-яё]",re.I)
LETTERS=re.compile(r"[a-zа-яё]",re.I)
WORD=re.compile(r"[а-яёa-z0-9]+",re.I)
MAX_EXTRACT_BYTES=4500

def digest(data): return hashlib.sha256(data).hexdigest()
def norm_id(value): return re.sub(r"\s+"," ",value.replace("_"," ").casefold().replace("ё","е")).strip()
def split(docid): return "validation" if int(digest(docid.encode())[:8],16)%10==0 else "train"
def source_url(url, host):
    p=urlparse(str(url))
    return p.scheme=="https" and p.hostname==host and p.username is None and p.password is None

def download(path,max_seconds):
    """No writing beyond a temporary directory, bounded size/time and SHA-256."""
    deadline=time.monotonic()+max_seconds
    h=hashlib.sha256(); size=0
    req=urllib.request.Request(WIKI_URL,headers={"User-Agent":UA})
    with urllib.request.urlopen(req,timeout=30) as r, Path(path).open("wb") as f:
        if urlparse(r.geturl()).scheme!="https": raise RuntimeError("Archive redirect must be HTTPS")
        while True:
            if time.monotonic()>deadline: raise TimeoutError("Pinned archive download time budget exhausted")
            data=r.read(1024*1024)
            if not data:break
            size+=len(data)
            if size>WIKI_SIZE: raise RuntimeError("Archive larger than pinned file")
            h.update(data);f.write(data)
            if size%(50*1024*1024)<1024*1024:print("Pinned wiki download bytes",size,flush=True)
    if size!=WIKI_SIZE or h.hexdigest()!=WIKI_SHA: raise RuntimeError("Pinned archive size/SHA256 mismatch")

def valid_article(row):
    title=row.get("title",""); cats=row.get("categories",[])
    if not isinstance(title,str) or not title or not isinstance(cats,list) or not all(isinstance(c,str) for c in cats):return False
    label=title+" "+" ".join(c.replace("_"," ") for c in cats)
    return bool(APPROVED.search(label)) and not DENY.search(label)

def strip_mdn(text):
    text=re.sub(r"\A---\s*\n.*?\n---\s*\n","",text,flags=re.S)
    text=re.sub(r"(?m)^```[^\n]*\n[\s\S]*?^```\s*$","\n",text)
    text=re.sub(r"\{\{[^{}]*\}\}"," ",text)
    text=re.sub(r"!\[[^\]]*\]\([^)]*\)"," ",text)
    text=re.sub(r"\[([^\]]+)\]\([^)]*\)",r"\1",text)
    text=re.sub(r"<[^>]*>"," ",text)
    text=re.sub(r"(?m)^#{1,6}\s+","",text)
    return html.unescape(text)

def extract(text):
    if not isinstance(text,str) or len(text)<300:return None
    # Deliberately discard references/lists/embedded markup, filter individual
    # paragraphs and also reject prohibited subject categories/title upstream.
    text=re.sub(r"(?im)^\s*(?:литература|ссылки|примечания|источники|см\. также|библиография)\s*[:=]*\s*$[\s\S]*","",text)
    out=[]; used=0
    for raw in re.split(r"\n+",text):
        p=re.sub(r"\s+"," ",raw).strip(" =\t")
        if len(p)<100 or len(p)>16000 or DENY.search(p) or PII.search(p) or re.search(r"https?://|\{\{|\[\[|\|",p):continue
        if not LETTERS.findall(p) or len(CYR.findall(p))/len(LETTERS.findall(p))<0.7:continue
        room=MAX_EXTRACT_BYTES-used-(2 if out else 0)
        if room<200:break
        b=p.encode("utf-8")
        if len(b)>room:
            p=b[:room].decode("utf-8",errors="ignore")
            # End at a sentence or word rather than an arbitrary byte.
            cut=max(p.rfind(". "),p.rfind("! "),p.rfind("? "))
            p=p[:cut+1] if cut>=100 else p.rsplit(" ",1)[0].strip()
        n=len(p.encode("utf-8"))
        if n<100:continue
        out.append(p);used+=n+(2 if used else 0)
    result="\n\n".join(out)
    if len(result.encode("utf-8"))<300:return None
    return result

def shingles(text):
    words=WORD.findall(text.casefold().replace("ё","е"))
    return {digest(" ".join(words[i:i+7]).encode())[:16] for i in range(len(words)-6)}

class Previous:
    def __init__(self,path):
        self.ids=set();self.hashes=set();self.validation=set();self.urls=set();self.titles=set()
        if path:
            with Path(path).open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():continue
                    d=json.loads(line); ident=d["id"]; text=d["text"]
                    self.ids.add(norm_id(ident)); self.hashes.add(digest(text.encode()))
                    if d.get("split")=="validation": self.validation.update(shingles(text))
                    if ident.startswith("wiki:"):self.titles.add(norm_id(ident[5:]))
                    if d.get("url"):self.urls.add(str(d["url"]).split("#",1)[0])
    def conflicts(self,ident,text,url=None,title=None):
        if norm_id(ident) in self.ids or digest(text.encode()) in self.hashes:return True
        if title and norm_id(title) in self.titles:return True
        if url and url.split("#",1)[0] in self.urls:return True
        s=shingles(text)
        # Reject near-copy of any previously held-out document even with a new title.
        return bool(s and len(s & self.validation)>=max(5,int(len(s)*0.08)))

def wiki_doc(row,prev):
    if not valid_article(row):return None
    title=row.get("title"); ident="wiki:"+title
    if norm_id(title) in prev.titles or norm_id(ident) in prev.ids:return None
    purl=row.get("page_url"); rurl=row.get("revision_url"); rev=row.get("revision_id")
    if not source_url(purl,"ru.wikipedia.org") or not source_url(rurl,"ru.wikipedia.org") or not isinstance(rev,int):return None
    raw=row.get("raw_text")
    if not isinstance(raw,str) or len(raw)>1000000:return None
    rawsha=row.get("raw_text_sha256")
    if not isinstance(rawsha,str) or digest(raw.encode())!=rawsha:raise ValueError("Pinned source row hash mismatch")
    text=extract(raw)
    if not text or prev.conflicts(ident,text,purl,title):return None
    return dict(id=ident,text=text,split=split(ident),sha256=digest(text.encode()),
                url=purl,authors=purl+"&action=history" if "?" in purl else purl+"?action=history",
                revision=rev,revision_url=rurl,license=LICENSE,license_url=LICENSE_URL,
                modified="Selected safe-topic readable paragraphs; normalized whitespace; bounded excerpt",
                provenance={"dataset":"TopicNet/RuWiki-Good-2026","dataset_revision":WIKI_REV,
                            "file":WIKI_FILE,"file_sha256":WIKI_SHA,"raw_text_sha256":rawsha,
                            "page_url":purl,"revision_url":rurl,"attribution":"Russian Wikipedia contributors"})

def select_wiki(path,prev,max_docs,max_seconds):
    # Deterministic hash-ranked sample independent of file order, bounded RAM.
    # Scan entire verified archive, retain only the lowest-ranked candidates.
    deadline=time.monotonic()+max_seconds
    heap=[]; scanned=0; accepted=0
    with gzip.open(path,"rb") as f:
        while True:
            if time.monotonic()>deadline:raise TimeoutError("Pinned archive scan time budget exhausted")
            line=f.readline(8*1024*1024+1)
            if not line:break
            if len(line)>8*1024*1024:raise RuntimeError("Oversized source record")
            row=json.loads(line); scanned+=1
            if scanned>18000:raise RuntimeError("More rows than expected")
            doc=wiki_doc(row,prev)
            if doc:
                accepted+=1
                rank=int(digest(("cerebra-extra-v1:"+doc["id"]).encode()),16)
                item=(-rank,doc["id"],doc)
                if len(heap)<max_docs:heapq.heappush(heap,item)
                elif item>heap[0]:heapq.heapreplace(heap,item)
            if scanned%2500==0:print("Pinned wiki scan",scanned,"accepted",accepted,flush=True)
    print("Pinned wiki scanned",scanned,"eligible",accepted,"retained",len(heap),flush=True)
    return [x[2] for x in sorted(heap,key=lambda x:(-x[0],x[1]))]

def mdn_docs(prev,seconds):
    deadline=time.monotonic()+seconds
    docs=[]
    for path in MDN_PATHS:
        if time.monotonic()>=deadline:
            print("Optional MDN time budget exhausted",flush=True);break
        rawurl=f"https://raw.githubusercontent.com/mdn/translated-content/{MDN_REV}/files/ru/{path}"
        pageurl="https://developer.mozilla.org/ru/docs/"+path.removesuffix("/index.md")
        ident="mdn:"+path
        if norm_id(ident) in prev.ids:continue
        try:
            req=urllib.request.Request(rawurl,headers={"User-Agent":UA})
            with urllib.request.urlopen(req,timeout=min(12,max(1,int(deadline-time.monotonic())))) as r:
                if not source_url(r.geturl(),"raw.githubusercontent.com"):raise ValueError("Untrusted MDN redirect")
                b=r.read(300001)
            if len(b)>300000:raise ValueError("MDN file oversized")
            md=b.decode("utf-8")
            # Opt out of any file declaring a different specific license.
            if re.search(r"(?im)^\s*license\s*:",md):continue
            text=extract(strip_mdn(md))
            if not text or prev.conflicts(ident,text,pageurl):continue
            docs.append(dict(id=ident,text=text,split=split(ident),sha256=digest(text.encode()),
                            url=pageurl,authors=f"https://github.com/mdn/translated-content/commits/{MDN_REV}/files/ru/{path}",
                            revision=MDN_REV,revision_url=rawurl,license="CC BY-SA 2.5 or later (prose)",
                            license_url="https://creativecommons.org/licenses/by-sa/2.5/",
                            modified="Markdown and code blocks removed; selected bounded Russian prose paragraphs",
                            provenance={"repository":"mdn/translated-content","commit":MDN_REV,"path":"files/ru/"+path,
                                        "file_sha256":digest(b),"attribution":"MDN contributors"}))
        except (OSError,ValueError,UnicodeError) as e:
            print("Optional MDN unavailable:",path,type(e).__name__,flush=True)
    print("Optional MDN accepted",len(docs),"/",len(MDN_PATHS),flush=True)
    return docs

def build(previous,out,max_docs,max_bytes,download_seconds,scan_seconds,mdn_seconds,cache,mdn_only=False):
    prev=Previous(previous)
    # Fetch small MDN source first; full Wiki is required unless explicitly skipped.
    mdn=mdn_docs(prev,mdn_seconds) if mdn_seconds>0 else []
    docs=[]
    if not mdn_only:
        with tempfile.TemporaryDirectory(prefix="cerebra-extra-") as directory:
            archive=Path(cache) if cache else Path(directory)/"articles.jsonl.gz"
            if cache:
                if not archive.is_file() or archive.stat().st_size!=WIKI_SIZE:raise RuntimeError("Cached archive size mismatch")
                with archive.open("rb") as f:actual=hashlib.file_digest(f,"sha256").hexdigest()
                if actual!=WIKI_SHA:raise RuntimeError("Cached archive checksum mismatch")
            else:download(archive,download_seconds)
            docs=select_wiki(archive,prev,max_docs,scan_seconds)
        if len(docs)<30:raise RuntimeError("Too few independently sourced safe Wiki documents")
    elif not mdn:
        raise RuntimeError("No optional MDN source available")
    # Write at most accepted data budget; no whole source archived/published.
    selected=[]; total=0; seen=set(); ids=set()
    # Protect validation split by rejecting overlapping text between selected documents.
    val=set(prev.validation)
    for doc in mdn+docs:
        if len(selected)>=max_docs:break
        n=len(doc["text"].encode())
        if total+n>max_bytes:continue
        ident=norm_id(doc["id"])
        if ident in ids or doc["sha256"] in seen:continue
        sh=shingles(doc["text"])
        if sh and len(sh & val)>=max(5,int(len(sh)*0.08)):continue
        selected.append(doc); total+=n; seen.add(doc["sha256"]); ids.add(ident)
        if doc["split"]=="validation":val.update(sh)
    # Reject training documents that overlap a later-added validation item.
    clean=[]
    for d in selected:
        sh=shingles(d["text"])
        if d["split"]=="validation" or not (sh and len(sh & val)>=max(5,int(len(sh)*0.08))):
            clean.append(d)
    selected=clean
    train=sum(d["split"]=="train" for d in selected)
    validation=len(selected)-train
    total=sum(len(d["text"].encode()) for d in selected)
    if not mdn_only and (train<30 or validation<2):
        raise RuntimeError("Too few independent train/validation records after de-duplication")
    if mdn_only and train<3:
        raise RuntimeError("Too few independent MDN training records after de-duplication")
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_name(out.name+".tmp")
    try:
        with tmp.open("w",encoding="utf-8") as f:
            for d in sorted(selected,key=lambda d:d["id"]):f.write(json.dumps(d,ensure_ascii=False)+"\n")
        os.replace(tmp,out)
    finally:
        if tmp.exists():tmp.unlink()
    print("Extra documents",len(selected),"train",train,"validation",validation,"UTF8 bytes",total,"file",str(out),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--previous",required=True);p.add_argument("--out",required=True)
    p.add_argument("--max-docs",type=int,default=800)
    p.add_argument("--max-bytes",type=int,default=2_000_000)
    p.add_argument("--download-seconds",type=int,default=360)
    p.add_argument("--scan-seconds",type=int,default=240)
    p.add_argument("--mdn-seconds",type=int,default=90,help="0 disables optional MDN")
    p.add_argument("--mdn-only",action="store_true",help="Only small pinned MDN files; explicitly skip full wiki archive")
    p.add_argument("--cache",help="Optional pre-downloaded archive; full pinned size/hash still verified")
    a=p.parse_args()
    if not 30<=a.max_docs<=6000 or not 100000<=a.max_bytes<=20_000_000 or not 1<=a.download_seconds<=600 or not 1<=a.scan_seconds<=600 or not 0<=a.mdn_seconds<=300:
        p.error("Outside hard corpus/time limits")
    if Path(a.previous).resolve()==Path(a.out).resolve():p.error("Use a new output file, not --previous")
    build(a.previous,a.out,a.max_docs,a.max_bytes,a.download_seconds,a.scan_seconds,a.mdn_seconds,a.cache,a.mdn_only)
