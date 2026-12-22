"""Synthesis 2: causal transformer, CPU trainer and terminal chat."""
import argparse, csv, json, math, random, time
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

# 256 byte tokens and four reserved symbols. No out-of-vocabulary words.
PAD, USER, BOT, END = 256,257,258,259
WINDOW = 1024
SIZES = {'mini': (128,5,4), 'core': (256,6,8)}

class Block(nn.Module):
    def __init__(self,d,heads):
        super().__init__()
        self.heads=heads
        self.norm=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,3*d)
        self.proj=nn.Linear(d,d)
        self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,4*d),nn.GELU(),nn.Linear(4*d,d))
    def forward(self,x):
        b,t,d=x.shape
        q,k,v=self.qkv(self.norm(x)).view(b,t,3,self.heads,d//self.heads).permute(2,0,3,1,4)
        y=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x=x+self.proj(y.transpose(1,2).reshape(b,t,d))
        return x+self.ff(x)

class Model(nn.Module):
    def __init__(self,size):
        super().__init__()
        d,l,h=SIZES[size]
        self.embed=nn.Embedding(260,d)
        self.pos=nn.Embedding(WINDOW,d)
        self.blocks=nn.Sequential(*(Block(d,h) for _ in range(l)),nn.LayerNorm(d))
        self.head=nn.Linear(d,260,bias=False)
    def forward(self,x):
        return self.head(self.blocks(self.embed(x)+self.pos(torch.arange(x.shape[1],device=x.device))))

def prompt(q):
    return [USER,*q.strip().lower().encode(),BOT]

@torch.no_grad()
def reply(m,q,history=(),limit=512):
    seq=prompt(q)
    if len(seq)>=WINDOW: return 'Слишком длинный вопрос.'
    for pair in reversed(history):
        if len(pair)+len(seq)+limit>WINDOW: break
        seq=pair+seq
    out=[]
    for _ in range(min(limit,WINDOW-len(seq))):
        token=int(m(torch.tensor([seq]))[0,-1].argmax())
        if token>=256: break
        out.append(token)
        seq.append(token)
    return bytes(out).decode(errors='replace')

def samples(path):
    rows=[]
    with open(path,encoding='utf-8') as f:
        for q,a in csv.reader(f,delimiter='\t',quoting=csv.QUOTE_NONE):
            if q.startswith('@class '): continue
            p=prompt(q)
            seq=p+list(a.encode())+[END]
            if len(seq)>WINDOW: raise ValueError('Long example: '+q)
            rows.append((seq,len(p)))
    if not rows: raise ValueError('Empty training data')
    return rows

def batch(rows):
    x=nn.utils.rnn.pad_sequence([torch.tensor(s) for s,_ in rows],batch_first=True,padding_value=PAD)
    y=x[:,1:].clone()
    for i,(_,start) in enumerate(rows): y[i,:start-1]=PAD
    return x[:,:-1],y

def run(a):
    torch.manual_seed(7)
    torch.set_num_threads(2)
    if a.chat:
        ck=torch.load(a.chat,map_location='cpu',weights_only=True)
        m=Model(ck['size'])
        m.load_state_dict(ck['weights'])
        m.eval()
        history=[]
        while True:
            try: q=input('> ')
            except EOFError: break
            if q=='/exit': break
            if q=='/reset': history.clear();continue
            ans=reply(m,q,history)
            print(ans)
            history.append(prompt(q)+list(ans.encode())+[END])
            history=history[-6:]
        return
    m=Model(a.size)
    params=sum(p.numel() for p in m.parameters())
    print('Parameters:',params,flush=True)
    opt=torch.optim.AdamW(m.parameters(),lr=0.001)
    if a.resume:
        ck=torch.load(a.resume,map_location='cpu',weights_only=True)
        if ck['size']!=a.size: raise ValueError('Mismatched size')
        m.load_state_dict(ck['weights'])
        opt.load_state_dict(ck['optimizer'])
    rows=samples(a.data)
    rows.sort(key=lambda r:len(r[0]))
    groups=[batch(rows[i:i+4]) for i in range(0,len(rows),4)]
    def loss(x,y):
        return F.cross_entropy(m(x).transpose(1,2),y,ignore_index=PAD)
    @torch.no_grad()
    def score():
        return sum(float(loss(x,y)) for x,y in groups)/len(groups)
    initial=score()
    rng=random.Random(7)
    for epoch in range(a.epochs):
        rng.shuffle(groups)
        for x,y in groups:
            opt.zero_grad(set_to_none=True)
            z=loss(x,y)
            z.backward()
            nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
            opt.step()
        if (epoch+1)%10==0: print('epoch',epoch+1,score(),flush=True)
    final=score()
    if not math.isfinite(final) or final>=initial: raise RuntimeError('No loss improvement')
    m.eval()
    torch.save(dict(size=a.size,weights=m.state_dict(),optimizer=opt.state_dict()),a.out)
    restored=Model(a.size).eval()
    restored.load_state_dict(torch.load(a.out,map_location='cpu',weights_only=True)['weights'])
    with torch.no_grad():
        x=torch.tensor([prompt('Привет')])
        torch.testing.assert_close(m(x),restored(x))
        torch.testing.assert_close(m(x),m(F.pad(x,(0,1),value=42))[:,:-1],atol=1e-4,rtol=1e-4)
        assert m(torch.zeros(1,WINDOW,dtype=torch.long)).shape==(1,WINDOW,260)
    answers={q:reply(restored,q,limit=120) for q in ['Привет','Что такое Unity','Гравитация','Что такое свет?']}
    report=dict(size=a.size,parameters=params,examples=len(rows),epochs=a.epochs,initial=initial,final=final,answers=answers)
    print(json.dumps(report,ensure_ascii=False),flush=True)
    Path(a.out+'.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--size',choices=SIZES,default='mini')
    p.add_argument('--data',default='snapshot/data.tsv')
    p.add_argument('--epochs',type=int,default=60)
    p.add_argument('--out',default='mini.pt')
    p.add_argument('--resume')
    p.add_argument('--chat')
    run(p.parse_args())
