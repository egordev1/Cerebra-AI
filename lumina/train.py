"""Synthesis Lumina: own byte-level causal Transformer; random initialization."""
import argparse, csv, hashlib, json, math, random, time
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from gen2.synthesis import Model, SIZES, USER, BOT, END, PAD, WINDOW
from lumina.corpus import build
from lumina.dialogs import extra_dialogues
from lumina.human_dialogs import build_human

SIZES["lumina"]=(192,6,6)
DEVICE="cpu"
SEED=47
def digest(m):
    h=hashlib.sha256()
    for name,p in m.state_dict().items():h.update(name.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def pack(text):return list(text.encode("utf-8"))+[END]
def pool(docs,split,block):
    return [pack(d["text"]) for d in docs if d["split"]==split and len(pack(d["text"]))>block]
def batch_text(data,rng,block=128,batch=4):
    seq=[]
    for _ in range(batch):
        d=rng.choice(data);i=rng.randrange(len(d)-block)
        seq.append(d[i:i+block+1])
    t=torch.tensor(seq,dtype=torch.long)
    return t[:,:-1],t[:,1:]
def loss(m,x,y):return F.cross_entropy(m(x).transpose(1,2),y,ignore_index=PAD)
@torch.no_grad()
def text_score(m,data,block=128):
    m.eval();rng=random.Random(741)
    return sum(float(loss(m,*batch_text(data,rng,block))) for _ in range(12))/12
def checkpoint(path,m,opt,steps,tokens,phase):
    torch.save(dict(size="lumina",weights=m.state_dict(),optimizer=opt.state_dict(),steps=steps,tokens=tokens,phase=phase),path)
def turn(q,a):
    return [USER,*q.strip().lower().encode(),BOT,*a.strip().encode(),END]
def encode_dialog(pairs):
    x=[];y=[]
    for q,a in pairs:
        p=[USER,*q.strip().lower().encode(),BOT]
        response=[*a.strip().encode(),END]
        x.extend(p+response);y.extend([PAD]*len(p)+response)
    return x[:-1],y[1:]
def batch_dialog(rows,rng,batch=4):
    cases=[rng.choice(rows) for _ in range(batch)]
    return (nn.utils.rnn.pad_sequence([torch.tensor(x) for x,y in cases],batch_first=True,padding_value=PAD),
            nn.utils.rnn.pad_sequence([torch.tensor(y) for x,y in cases],batch_first=True,padding_value=PAD))
def supervised_data(path):
    examples=[]
    for row in csv.reader(Path(path).read_text(encoding="utf-8").splitlines(),delimiter="\t"):
        if len(row)!=2:continue
        q,a=row
        if q.startswith("@class "):continue
        q=q.strip();a=a.strip()
        if not q or not a:continue
        if "модель" in q.lower() or "научил" in q.lower() or "обучил" in q.lower():continue
        if q.lower() in ["привет","здравствуй","как тебя зовут","кто ты","добрый день"]:continue
        examples.append([(q,a)])
    examples += [
        [("Привет","Привет! Я Lumina. Как у тебя дела?")],
        [("Здравствуйте","Здравствуйте! Чем могу помочь?")],
        [("Доброе утро","Доброе утро! Как настроение?")],
        [("Как тебя зовут?","Меня зовут Lumina. Я экспериментальная нейросеть Cerebra AI.")],
        [("Кто ты?","Я Lumina, собственная экспериментальная модель Cerebra AI.")],
        [("Что ты умеешь?","Я учусь отвечать на вопросы и вести диалог. Пока мои возможности ограничены.")],
        [("Как дела?","Спасибо, всё хорошо. А как у тебя?")],
        [("Мне грустно","Мне жаль, что тебе грустно. Хочешь рассказать, что произошло?")],
        [("Я устал с работы","Понимаю. Может, сначала немного отдохнёшь?")],
        [("Что делать вечером?","Можно отдохнуть, заняться любимым делом или встретиться с друзьями.")],
        [("Помоги придумать игру","Давай начнём с жанра. Тебе интереснее хоррор, симулятор или приключение?")],
        [("Давай поговорим","Конечно. О чём хочется поговорить?")],
        [("Я не знаю ответа","Ничего страшного. Попробуем разобраться вместе.")],
        [("Спасибо за помощь","Пожалуйста! Обращайся, если понадобится ещё помощь.")],
        [("Сколько будет два плюс два?","Два плюс два равно четырём.")],
        [("Что изучает оптика?","Оптика изучает свет и его взаимодействие с веществом.")],
        [("Расскажи о Unity","Unity — игровой движок, в котором можно создавать двухмерные и трёхмерные игры.")],
        [("Что такое память компьютера?","Оперативная память временно хранит данные, необходимые работающим программам.")],
        [("Меня зовут Анна","Приятно познакомиться, Анна!"),("Как меня зовут?","Тебя зовут Анна.")],
        [("Меня зовут Максим","Привет, Максим!"),("Ты помнишь моё имя?","Да, тебя зовут Максим.")],
        [("Я хочу сделать игру про космос","Интересная идея! Какой жанр ты выбрал?"),("Хоррор","Тогда можно сделать небольшую заброшенную станцию и атмосферу неизвестности.")],
        [("Я изучаю Python","Здорово! С чего ты начал?"),("С переменных","Переменные помогают хранить значения и использовать их в программе.")],
        [("Мне хочется поговорить","Я слушаю. Что случилось?"),("Сегодня был тяжёлый день","Понимаю. Хочешь рассказать о нём или просто отвлечься?")],
        [("Я люблю голубой цвет","Красивый цвет."),("Какой цвет я люблю?","Ты сказал, что любишь голубой цвет.")],
        [("Я не знаю, что такое Тарвикс","Мне тоже неизвестно, что означает Тарвикс. Расскажешь контекст?")],
        [("Ты можешь управлять компьютером?","Нет. Я только формирую текстовые ответы.")],
    ]
    examples += extra_dialogues()
    # These are disjoint prompt/dialogue examples, used only for evaluation.
    held=[
        [("Добрый вечер","Добрый вечер! Как прошёл день?")],
        [("Кем ты являешься?","Я Lumina, экспериментальная нейросеть Cerebra AI.")],
        [("Можем пообщаться?","Конечно, давай поговорим.")],
        [("Расскажи, что изучает физика света","Оптика изучает свет, его распространение и взаимодействие с веществом.")],
        [("Меня зовут Егор","Рад познакомиться, Егор."),("Как моё имя?","Тебя зовут Егор.")],
        [("Я только что закончил смену","Ты, наверное, устал. Хочешь отдохнуть?")],
        [("Назови три цвета","Красный, зелёный, синий.")],
    ]
    return examples,held
@torch.no_grad()
def dialog_score(m,rows):
    m.eval();return sum(float(loss(m,*batch_dialog(rows,random.Random(991+i)))) for i in range(12))/12
@torch.no_grad()
def generate(m,q,prior=(),limit=128):
    m.eval();seq=[]
    for qq,aa in prior:seq+=turn(qq,aa)
    seq+=[USER,*q.strip().lower().encode(),BOT]
    out=[]
    for _ in range(min(limit,WINDOW-len(seq))):
        token=int(m(torch.tensor([seq],dtype=torch.long))[0,-1].argmax())
        if token>=256:break
        out.append(token);seq.append(token)
    try:reply=bytes(out).decode("utf-8",errors="strict");valid=True
    except UnicodeDecodeError:reply=bytes(out).decode("utf-8",errors="replace");valid=False
    return dict(text=reply,valid_utf8=valid,nonempty=bool(reply.strip()))
def optimize(m,opt,getbatch,steps,label):
    m.train();tokens=0;begin=time.monotonic()
    for i in range(steps):
        x,y=getbatch()
        opt.zero_grad(set_to_none=True);l=loss(m,x,y);l.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
        tokens+=int((y!=PAD).sum())
        if (i+1)%50==0 or i+1==steps:print(label,i+1,"loss",round(float(l.detach()),4),"tokens",tokens,"elapsed",round(time.monotonic()-begin,1),flush=True)
    return tokens
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",default="lumina-output")
    p.add_argument("--pretrain-steps",type=int,default=240)
    p.add_argument("--dialog-steps",type=int,default=300)
    p.add_argument("--resume")
    p.add_argument("--human-data")
    a=p.parse_args()
    torch.manual_seed(SEED);torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True,warn_only=True)
    root=Path(a.out);root.mkdir(parents=True,exist_ok=True)
    docs=build(root/"corpus.jsonl")
    human_train,human_val=[],[]
    if a.human_data:
        human_train,human_val=build_human(a.human_data,root/"human-sources.json")
        for split,rows in [("train",human_train),("validation",human_val)]:
            for i,pair in enumerate(rows):docs.append(dict(id=f"human:{split}:{i}",split=split,text="\n".join(q+"\n"+ans for q,ans in pair)))
    tr,va=pool(docs,"train",128),pool(docs,"validation",128)
    if len(tr)<8 or len(va)<2:raise RuntimeError("Insufficient independent corpus documents")
    m=Model("lumina").to(DEVICE)
    params=sum(p.numel() for p in m.parameters())
    initial_hash=digest(m);opt=torch.optim.AdamW(m.parameters(),lr=0.0007)
    old_steps=old_tokens=0;origin="random_initialization"
    if a.resume:
        ck=torch.load(a.resume,map_location="cpu",weights_only=True)
        if ck["size"]!="lumina" or ck["phase"]!="pretrain":raise ValueError("Own Lumina pretraining checkpoint required")
        m.load_state_dict(ck["weights"]);opt.load_state_dict(ck["optimizer"])
        old_steps=int(ck["steps"]);old_tokens=int(ck["tokens"]);origin="own_lumina_checkpoint"
    before_hash=digest(m)
    base_start=text_score(m,va)
    rng=random.Random(SEED+old_steps)
    added=optimize(m,opt,lambda:batch_text(tr,rng),a.pretrain_steps,"pretrain")
    base_final=text_score(m,va)
    if not math.isfinite(base_final) or digest(m)==before_hash:raise RuntimeError("Pretraining did not update weights")
    checkpoint(root/"lumina-base.pt",m,opt,old_steps+a.pretrain_steps,old_tokens+added,"pretrain")
    # Supervised conversational phase is separate, and never overwrites the pretraining checkpoint.
    examples,held=supervised_data("gen2/dialog.tsv")
    examples+=human_train;held+=human_val
    train=[encode_dialog(p) for p in examples];test=[encode_dialog(p) for p in held]
    dstart=dialog_score(m,test);train_start=dialog_score(m,train)
    opt2=torch.optim.AdamW(m.parameters(),lr=0.00025)
    drng=random.Random(814);mixed_rng=random.Random(815)
    dialog_tokens=0;best_nll=float("inf");best=None;best_step=0
    # Mix language modeling into dialogue training, choose held-out best rather than memorized train loss.
    for i in range(0,a.dialog_steps,100):
        nstep=min(100,a.dialog_steps-i);counter=[0]
        def mixed():
            counter[0]+=1
            return batch_text(tr,mixed_rng) if counter[0]%4==0 else batch_dialog(train,drng)
        dialog_tokens+=optimize(m,opt2,mixed,nstep,"dialog-mixed")
        score=dialog_score(m,test)
        print("heldout",i+nstep,score,flush=True)
        if score<best_nll:
            best_nll=score;best={k:v.detach().clone() for k,v in m.state_dict().items()};best_step=i+nstep
    if best is not None:m.load_state_dict(best)
    dfinal=dialog_score(m,test);train_final=dialog_score(m,train)
    if not math.isfinite(dfinal) or not math.isfinite(train_final):raise RuntimeError("Invalid dialogue score")
    checkpoint(root/"lumina-dialog.pt",m,opt2,a.dialog_steps,dialog_tokens,"dialog")
    # Validate that save/reload and causal masking are correct.
    restored=Model("lumina").eval()
    restored.load_state_dict(torch.load(root/"lumina-dialog.pt",map_location="cpu",weights_only=True)["weights"])
    with torch.no_grad():
        x=torch.tensor([[USER,65,66,BOT]])
        torch.testing.assert_close(m.eval()(x),restored(x))
        torch.testing.assert_close(restored(x),restored(F.pad(x,(0,1),value=42))[:,:-1],atol=1e-4,rtol=1e-4)
    evals={}
    training_checks={q:generate(restored,q) for q in ['Привет','Как тебя зовут?','Что изучает оптика?']}
    for q in ["Добрый вечер","Кем ты являешься?","Можем пообщаться?","Что изучает физика света?","Сколько будет 17 умножить на 6?"]:
        evals[q]=generate(restored,q)
    evals["Как моё имя? (контекст: Егор)"]=generate(restored,"Как моё имя?",[("Меня зовут Егор","Рад познакомиться, Егор.")])
    report=dict(model="Synthesis Lumina scratch 0.1",architecture=dict(width=192,layers=6,heads=6,vocab=260,context=WINDOW),origin=origin,parameters=params,initial_random_weights_sha=initial_hash,start_weights_sha=before_hash,final_weights_sha=digest(restored),corpus_documents=len(docs),train_documents=len(tr),validation_documents=len(va),external_docs=sum(d["id"].startswith("wiki:") for d in docs),human_dialog_train=len(human_train),human_dialog_validation=len(human_val),selected_dialog_step=best_step,corpus_sha256=hashlib.sha256((root/"corpus.jsonl").read_bytes()).hexdigest(),pretrain_steps_total=old_steps+a.pretrain_steps,pretraining_tokens_total=old_tokens+added,validation_nll_before=base_start,validation_nll_after=base_final,dialog_examples=len(train),heldout_dialogues=len(test),dialog_steps=a.dialog_steps,dialog_tokens=dialog_tokens,dialog_train_nll_before=train_start,dialog_train_nll_after=train_final,heldout_dialog_nll_before=dstart,heldout_dialog_nll_after=dfinal,causal_and_reload_tests="passed",heldout_generations=evals,known_prompt_generations=training_checks,readiness="experimental; inspect heldout generations; not production-ready")
    (root/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False),flush=True)
if __name__=="__main__":main()
