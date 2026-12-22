"""Own deterministic byte BPE; no external vocabulary or model."""
import collections, hashlib, heapq, json, re
from pathlib import Path
PAD, USER, BOT, END = 256,257,258,259
START = 260
def chunks(text):
    # Keep byte-aligned punctuation/space/word boundaries; bound pathological long runs.
    for piece in re.findall(r"\s+|\w+|[^\w\s]+",text,re.UNICODE):
        raw=piece.encode("utf-8")
        for i in range(0,len(raw),128):yield raw[i:i+128]

def merge(seq,pair,new):
    a,b=pair;out=[];i=0
    while i<len(seq):
        if i+1<len(seq) and (seq[i],seq[i+1])==(a,b):out.append(new);i+=2
        else:out.append(seq[i]);i+=1
    return tuple(out)

class ByteBPE:
    def __init__(self,merges=()):
        self.merges=[tuple(p) for p in merges]
        self.ranks={p:i for i,p in enumerate(self.merges)}
        self.bytes={i:bytes([i]) for i in range(256)}
        for i,(a,b) in enumerate(self.merges):self.bytes[START+i]=self.bytes[a]+self.bytes[b]
        if len(self.ranks)!=len(self.merges):raise ValueError("Duplicate BPE pairs")
    @property
    def size(self):return START+len(self.merges)
    @classmethod
    def train(cls,texts,vocab=2048):
        if not START<=vocab<=32768:raise ValueError("Vocabulary")
        words=collections.Counter(tuple(b) for text in texts for b in chunks(text))
        keys=sorted(words);seqs=list(keys);counts=[words[w] for w in keys]
        freq=collections.Counter();positions=collections.defaultdict(set)
        pair_counts=[collections.Counter(zip(w,w[1:])) for w in seqs]
        for j,c in enumerate(pair_counts):
            for p,n in c.items():freq[p]+=n*counts[j];positions[p].add(j)
        heap=[(-n,p) for p,n in freq.items()];heapq.heapify(heap);merges=[]
        while heap and START+len(merges)<vocab:
            neg,p=heapq.heappop(heap)
            if -neg!=freq[p]:continue
            if -neg<2:break
            new=START+len(merges);merges.append(p)
            for j in sorted(positions[p]):
                old=pair_counts[j]
                seqs[j]=merge(seqs[j],p,new)
                cur=collections.Counter(zip(seqs[j],seqs[j][1:]))
                pair_counts[j]=cur
                for q in old.keys()|cur.keys():
                    delta=cur[q]-old[q]
                    if delta:
                        freq[q]+=delta*counts[j]
                        if cur[q]:positions[q].add(j)
                        else:positions[q].discard(j)
                        if freq[q]>=2:heapq.heappush(heap,(-freq[q],q))
            # Pair type is now absent, so it cannot be selected again.
        return cls(merges)
    def encode(self,text):
        out=[]
        for piece in chunks(text):
            seq=tuple(piece)
            while len(seq)>=2:
                p=min(zip(seq,seq[1:]),key=lambda q:self.ranks.get(q,10**9))
                rank=self.ranks.get(p)
                if rank is None:break
                seq=merge(seq,p,START+rank)
            out.extend(seq)
        return out
    def decode(self,ids,errors="strict"):
        return b"".join(self.bytes[i] for i in ids if i not in (PAD,USER,BOT,END)).decode("utf-8",errors=errors)
    def save(self,path):
        Path(path).write_text(json.dumps({"format":"lumina-byte-bpe-v1","specials":{"pad":PAD,"user":USER,"bot":BOT,"end":END},"merges":self.merges},separators=(",",":"))+"\n",encoding="utf-8")
    @classmethod
    def load(cls,path):
        p=json.loads(Path(path).read_text(encoding="utf-8"))
        if p["format"]!="lumina-byte-bpe-v1":raise ValueError("Unexpected tokenizer format")
        return cls(p["merges"])
