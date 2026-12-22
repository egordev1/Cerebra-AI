"""Scratch 10M pretraining/SFT. Run with python -m lumina10m.train."""
import argparse, csv, hashlib, json, math, random, time
from pathlib import Path
import torch
from torch.nn import functional as F
from .model import Model,CONFIG
from .tokenizer import ByteBPE,PAD,USER,BOT,END
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def model_hash(m):
    h=hashlib.sha256()
    for k,v in m.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def corpus(path):
    docs=[json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if any(d["split"] not in ("train","validation") or not d["text"].strip() for d in docs):raise ValueError("Invalid corpus")
    tr={};va={}
    for d in docs:
        t=d["text"].strip()
        key=hashlib.sha256(" ".join(t.lower().split()).encode()).hexdigest()
        (tr if d["split"]=="train" else va)[key]=t
    # Ensure no exact normalized text leakage across partitions.
    for k in set(tr)&set(va):del tr[k]
    if not tr or not va:raise ValueError("Empty split")
    return list(tr.values()),list(va.values())
def get_dialogues(human_data,manifest):
    from lumina.dialogs import extra_dialogues
    train=[]
    for row in csv.reader(Path("gen2/dialog.tsv").read_text(encoding="utf-8").splitlines(),delimiter="\t"):
        if len(row)==2 and not row[0].startswith("@class "):
            if row[0].strip().lower() in ("привет","здравствуй","как тебя зовут","кто ты","добрый день"):continue
            train.append([(row[0].strip(),row[1].strip())])
    train+=extra_dialogues()
    train += [[("Привет","Привет! Я Lumina. Как у тебя дела?")],
              [("Как тебя зовут?","Меня зовут Lumina. Я собственная экспериментальная модель Cerebra AI.")],
              [("Что изучает оптика?","Оптика изучает свет и его взаимодействие с веществом.")],
              [("Меня зовут Анна","Приятно познакомиться, Анна!"),("Как меня зовут?","Тебя зовут Анна.")],
              [("Я люблю голубой цвет","Красивый цвет."),("Какой цвет я люблю?","Ты сказал, что любишь голубой цвет.")]]
    held=[[("Добрый вечер","Добрый вечер! Как прошёл день?")],
          [("Кем ты являешься?","Я Lumina, экспериментальная нейросеть Cerebra AI.")],
          [("Можем пообщаться?","Конечно, давай поговорим.")],
          [("Расскажи, что изучает физика света","Оптика изучает свет, его распространение и взаимодействие с веществом.")],
          [("Меня зовут Егор","Рад познакомиться, Егор."),("Как моё имя?","Тебя зовут Егор.")],
          [("Я только что закончил смену","Ты, наверное, устал. Хочешь отдохнуть?")],
          [("Назови три цвета","Красный, зелёный, синий.")]]
    hc=(0,0)
    if human_data:
        from lumina.human_dialogs import build_human
        ht,hv=build_human(human_data,manifest); hc=(len(ht),len(hv));train+=ht;held+=hv
    norm=lambda q:" ".join(q.casefold().split()).rstrip("?!.,")
    hold_q={norm(q) for pairs in held for q,a in pairs}
    train=[p for p in train if not any(norm(q) in hold_q for q,a in p)]
    return train,held,hc
def encode_dialog(tok,pairs):
    x=[];y=[]
    for q,a in pairs:
        p=[USER,*tok.encode(q.strip()),BOT];r=[*tok.encode(a.strip()),END]
        x.extend(p+r);y.extend([PAD]*len(p)+r)
    return (x[:-1],y[1:]) if 1<len(x)<=CONFIG["context"]+1 else None
def text_batch(pool,rng,block,batch):
    cases=[]
    for _ in range(batch):
        seq=rng.choice(pool);i=rng.randrange(len(seq)-block);cases.append(seq[i:i+block+1])
    t=torch.tensor(cases,dtype=torch.long)
    return t[:,:-1],t[:,1:]
def dialog_batch(rows,rng,batch):
    selected=[rng.choice(rows) for _ in range(batch)]
    return tuple(torch.nn.utils.rnn.pad_sequence([torch.tensor(r[i]) for r in selected],batch_first=True,padding_value=PAD) for i in (0,1))
def loss(m,x,y,reduction="mean"):
    return F.cross_entropy(m(x).transpose(1,2),y,ignore_index=PAD,reduction=reduction)
@torch.no_grad()
def score(m,batches):
    m.eval();n=0;s=0
    for x,y in batches:
        s+=float(loss(m,x,y,"sum"));n+=int((y!=PAD).sum())
    if not n:raise RuntimeError("No validation targets")
    return s/n
def checkpoint(path,m,opt,metadata):
    temp=path.with_suffix(".tmp")
    torch.save(dict(format="lumina10m-v1",weights=m.state_dict(),optimizer=opt.state_dict(),config=CONFIG,**metadata),temp)
    temp.replace(path)
def optimize(m,opt,get,steps,phase):
    m.train();tokens=0;begin=time.monotonic()
    for i in range(steps):
        x,y=get(i);opt.zero_grad(set_to_none=True);l=loss(m,x,y);l.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
        tokens+=int((y!=PAD).sum())
        if (i+1)%100==0 or i+1==steps:print(phase,i+1,"nll",round(float(l.detach()),4),"tokens",tokens,"elapsed",round(time.monotonic()-begin,1),flush=True)
    return tokens
@torch.no_grad()
def generate(m,tok,q,prior=(),limit=96):
    m.eval();seq=[]
    for qq,aa in prior:seq += [USER,*tok.encode(qq),BOT,*tok.encode(aa),END]
    seq += [USER,*tok.encode(q),BOT]
    out=[];stopped=False
    for _ in range(min(limit,CONFIG["context"]-len(seq))):
        logits=m(torch.tensor([seq],dtype=torch.long))[0,-1].clone()
        logits[PAD:END]=float("-inf");logits[tok.size:]=float("-inf")
        token=int(logits.argmax())
        if token==END:stopped=True;break
        out.append(token);seq.append(token)
    try:reply=tok.decode(out);valid=True
    except UnicodeDecodeError:reply=tok.decode(out,errors="replace");valid=False
    return dict(text=reply,valid_utf8=valid,nonempty=bool(reply.strip()),ended=stopped)
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--corpus",required=True);p.add_argument("--human-data");p.add_argument("--out",required=True)
    p.add_argument("--pretrain-steps",type=int,default=2000);p.add_argument("--dialog-steps",type=int,default=900)
    p.add_argument("--block",type=int,default=128);p.add_argument("--batch",type=int,default=4);p.add_argument("--threads",type=int,default=2)
    p.add_argument("--seed",type=int,default=47);p.add_argument("--resume");p.add_argument("--resume-tokenizer");a=p.parse_args()
    if not 1<=a.pretrain_steps<=10000 or not 1<=a.dialog_steps<=5000 or not 16<=a.block<=CONFIG["context"] or not 1<=a.batch<=16:raise ValueError("Training bounds")
    if a.resume and not a.resume_tokenizer:raise ValueError("Resume requires original tokenizer")
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if (out/"lumina10-base.pt").exists() or (out/"lumina10-dialog.pt").exists():raise ValueError("Choose new output directory; checkpoints are immutable")
    torch.manual_seed(a.seed);torch.set_num_threads(a.threads);torch.use_deterministic_algorithms(True,warn_only=True)
    trdocs,vadocs=corpus(a.corpus)
    dialogs,held,hc=get_dialogues(a.human_data,out/"human-sources.json")
    tokenizer=ByteBPE.load(a.resume_tokenizer) if a.resume else ByteBPE.train(trdocs + [q+"\n"+ans for pairs in dialogs for q,ans in pairs],CONFIG["vocab"])
    if tokenizer.size!=CONFIG["vocab"]:raise ValueError("Not enough training data for full 2048 vocabulary")
    tokpath=out/"tokenizer.json";tokenizer.save(tokpath)
    th=sha(tokpath)
    for probe in ("Привет, Lumina!","Ёж 🦔\n"," abc\t123"):
        assert tokenizer.decode(tokenizer.encode(probe))==probe
        assert ByteBPE.load(tokpath).encode(probe)==tokenizer.encode(probe)
    def pool(docs): return [seq for d in docs if len(seq:=tokenizer.encode(d)+[END])>a.block]
    tr,va=pool(trdocs),pool(vadocs)
    if len(tr)<8 or len(va)<2:raise ValueError("Too few independent documents for block size")
    train=[r for d in dialogs if (r:=encode_dialog(tokenizer,d))]
    test=[r for d in held if (r:=encode_dialog(tokenizer,d))]
    if not train or not test:raise ValueError("Missing dialogue split")
    m=Model();params=sum(t.numel() for t in m.parameters());assert params==10105920
    initial=model_hash(m);opt=torch.optim.AdamW(m.parameters(),lr=4e-4)
    old_steps=old_tokens=0;origin="random_initialization"
    if a.resume:
        ck=torch.load(a.resume,map_location="cpu",weights_only=True)
        if ck["format"]!="lumina10m-v1" or ck["config"]!=CONFIG or ck["phase"]!="pretrain" or ck["tokenizer_sha256"]!=th:raise ValueError("Wrong checkpoint or tokenizer; never load the 3M checkpoint into 10M")
        m.load_state_dict(ck["weights"]);opt.load_state_dict(ck["optimizer"])
        old_steps=int(ck["steps"]);old_tokens=int(ck["tokens"]);origin="own_10m_checkpoint"
    start=model_hash(m)
    text_eval_rng=random.Random(741)
    text_eval=[text_batch(va,text_eval_rng,a.block,a.batch) for _ in range(24)]
    d_eval=[dialog_batch(test,random.Random(991+i),a.batch) for i in range(24)]
    d_train_eval=[dialog_batch(train,random.Random(661+i),a.batch) for i in range(24)]
    before=score(m,text_eval)
    rng=random.Random(a.seed+old_steps)
    added=optimize(m,opt,lambda _:text_batch(tr,rng,a.block,a.batch),a.pretrain_steps,"pretrain")
    after=score(m,text_eval)
    if not math.isfinite(after) or model_hash(m)==start:raise RuntimeError("No finite training update")
    md=dict(phase="pretrain",steps=old_steps+a.pretrain_steps,tokens=old_tokens+added,tokenizer_sha256=th,corpus_sha256=sha(a.corpus))
    checkpoint(out/"lumina10-base.pt",m,opt,md)
    d_before=score(m,d_eval);train_before=score(m,d_train_eval)
    opt2=torch.optim.AdamW(m.parameters(),lr=1.5e-4);rng2=random.Random(814);mixed=random.Random(815)
    dtokens=0;best_nll=float("inf");best_step=0;intermediate=[]
    # Separate mixed supervised phase; choose best validation checkpoint and matching optimizer.
    for j in range(0,a.dialog_steps,100):
        n=min(100,a.dialog_steps-j)
        dtokens+=optimize(m,opt2,lambda i:text_batch(tr,mixed,a.block,a.batch) if (j+i)%4==3 else dialog_batch(train,rng2,a.batch),n,"dialog")
        ds=score(m,d_eval)
        if (j+n)%300==0 or j+n==a.dialog_steps:
            probe={q:generate(m,tokenizer,q,limit=64) for q in ['Привет','Можем пообщаться?','Что изучает оптика?']}
            intermediate.append(dict(step=j+n,validation_nll=ds,answers=probe))
            (out/'intermediate.json').write_text(json.dumps(intermediate,ensure_ascii=False,indent=2),encoding='utf-8')
            print('INTERMEDIATE_CHAT',json.dumps(intermediate[-1],ensure_ascii=False),flush=True)
        if math.isfinite(ds) and ds<best_nll:
            best_nll=ds;best_step=j+n
            checkpoint(out/"lumina10-dialog.pt",m,opt2,dict(md,phase="dialog",steps=best_step,tokens=dtokens))
    ck=torch.load(out/"lumina10-dialog.pt",map_location="cpu",weights_only=True)
    m.load_state_dict(ck["weights"]);m.eval()
    restored=Model().eval();restored.load_state_dict(ck["weights"])
    with torch.no_grad():
        x=torch.tensor([[USER,65,66,BOT]])
        torch.testing.assert_close(m(x),restored(x))
        torch.testing.assert_close(restored(x),restored(F.pad(x,(0,1),value=42))[:,:-1],atol=1e-4,rtol=1e-4)
    prompts=["Привет","Как тебя зовут?","Добрый вечер","Кем ты являешься?","Что изучает физика света?","Сколько будет 17 умножить на 6?","Можем пообщаться?","Что такое протокол Квандер-527?","Какая столица на вымышленной планете Тарвикс?"]
    results={q:generate(restored,tokenizer,q) for q in prompts}
    results["Как моё имя? (контекст: Егор)"]=generate(restored,tokenizer,"Как моё имя?",[("Меня зовут Егор","Рад познакомиться, Егор.")])
    report=dict(model="Lumina 10M scratch",origin=origin,config=CONFIG,parameters=params,initial_random_weights_sha=initial,start_weights_sha=start,final_weights_sha=model_hash(restored),tokenizer_sha256=th,tokenizer_size=tokenizer.size,tokenizer_train_only=True,corpus_sha256=sha(a.corpus),train_documents=len(trdocs),validation_documents=len(vadocs),train_corpus_tokens=sum(map(len,tr)),validation_corpus_tokens=sum(map(len,va)),human_train=hc[0],human_validation=hc[1],dialog_train=len(train),dialog_validation=len(test),pretrain_steps=md["steps"],pretrain_tokens=md["tokens"],validation_nll_before=before,validation_nll_after=after,dialog_train_nll_before=train_before,dialog_train_nll_after=score(restored,d_train_eval),dialog_validation_nll_before=d_before,dialog_validation_nll_after=best_nll,dialog_best_step=best_step,dialog_mixed_tokens_processed=dtokens,dialog_best_tokens=ck["tokens"],checks="tokenizer roundtrip, finite update, save/reload and causality passed",generations=results,readiness="experimental; inspect heldout generations, not production quality")
    (out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False),flush=True)
if __name__=="__main__":main()
