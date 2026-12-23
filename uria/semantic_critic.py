"""Small scratch TRAINING-ONLY semantic critic. No pretrained inputs, no inference dependency."""
import random,time
import torch
from torch import nn
from torch.nn import functional as F
from native128_v20 import object_native128
from shapes import TRAIN as SHAPE_TRAIN, draw as shape_draw
from objects_v6 import TRAIN,KINDS
NAMES=("круг","квадрат","треугольник")+tuple(KINDS)
class SemanticCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(4,16,3,padding=1),nn.GroupNorm(4,16),nn.SiLU(),nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1),nn.GroupNorm(4,32),nn.SiLU(),nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1),nn.GroupNorm(8,64),nn.SiLU(),nn.AdaptiveAvgPool2d((4,4)),nn.Flatten(),nn.Linear(1024,96),nn.SiLU())
        self.head=nn.Linear(96,len(NAMES))
    def forward(self,x):
        if x.shape[-2:]!=(32,32):x=F.interpolate(x,size=(32,32),mode="area")
        x=x.clamp(-1,1);mask=torch.sigmoid(7*(x.max(1,keepdim=True).values+.4))
        feat=self.net(torch.cat((x,mask),dim=1));return self.head(feat),feat
def choose_data(n,seed,dev=False):
    rng=random.Random(seed);g=torch.Generator().manual_seed(seed);xs=[];ys=[]
    # Distinct renderer seed families: train uses original source; dev parameter augmentation
    # uses contrast, translation, scale by deterministic transforms absent from train.
    for i in range(n):
        k=i%len(NAMES);name=NAMES[k]
        if k<3:
            opts=[x for x in SHAPE_TRAIN if x[1]==name];combo=opts[rng.randrange(len(opts))];x=shape_draw(combo,(900000000000 if dev else 700000000000)+seed*100000+i,128)
        else:
            opts=[x for x in TRAIN if x[0]==name];combo=opts[rng.randrange(len(opts))];x=object_native128(combo,(900000000000 if dev else 700000000000)+seed*100000+i)
        # Randomize background and modest contrast; disjoint larger shifts and scale at dev.
        x=F.avg_pool2d(x[None],4)[0]
        scale=rng.choice((26,28,34,36) if dev else (27,29,31,33,35))
        z=F.interpolate(x[None],size=(scale,scale),mode="bilinear",align_corners=False)[0]
        pad=torch.full((3,38,38),-.84);off=(38-scale)//2;pad[:,off:off+scale,off:off+scale]=z
        dx=rng.choice((-3,-2,2,3)) if dev else rng.choice((-1,0,1))
        dy=rng.choice((-2,2)) if dev else rng.choice((-1,0,1))
        x=pad[:,3+dy:35+dy,3+dx:35+dx]
        x=(x*(rng.uniform(.86,1.08) if dev else rng.uniform(.87,1.10))+.015*torch.randn(x.shape,generator=g)).clamp(-1,1)
        xs.append(x);ys.append(k)
    return torch.stack(xs),torch.tensor(ys)
def train_critic(seed=230173,smoke=False):
    start=time.monotonic();torch.manual_seed(seed)
    train_x,train_y=choose_data(3200,seed,False);dev_x,dev_y=choose_data(320,seed+1007,True);audit_x,audit_y=choose_data(320,seed+2007,True)
    m=SemanticCritic();opt=torch.optim.AdamW(m.parameters(),lr=2e-3);g=torch.Generator().manual_seed(seed+7)
    def assess(x=dev_x,y=dev_y):
        m.eval()
        with torch.no_grad():pred=torch.cat([m(z)[0].argmax(1) for z in x.split(64)])
        group={}
        for name,ids in (("shape",y<3),("object",y>=3)):
            group[name]=float((pred[ids]==y[ids]).float().mean())
        group["all"]=float((pred==y).float().mean())
        group["per_class"]={NAMES[i]:float((pred[y==i]==i).float().mean()) for i in range(len(NAMES))}
        return group
    initial=assess();epoch_scores=[]
    for epoch in range(30):
        m.train()
        for ids in torch.randperm(len(train_x),generator=g).split(64):
            logits,_=m(train_x[ids]);l=F.cross_entropy(logits,train_y[ids]);opt.zero_grad(set_to_none=True);l.backward();opt.step()
        score=assess();epoch_scores.append(score)
        if score["shape"]>=.93 and score["object"]>=.93 and min(score["per_class"].values())>=.80:break
    final=assess();assert final["shape"]>=.90 and final["object"]>=.90 and min(final["per_class"].values())>=.75,final
    audit=assess(audit_x,audit_y);assert audit["shape"]>=.90 and audit["object"]>=.90 and min(audit["per_class"].values())>=.75,audit
    m.eval();m.requires_grad_(False)
    report=dict(parameters=sum(x.numel() for x in m.parameters()),train_examples=len(train_y),dev_examples=len(dev_y),audit_examples=len(audit_y),train_seed=seed,dev_seed=seed+1007,audit_seed=seed+2007,development_transform="train scales27/29/31/33/35, shifts0/1; dev scales26/28/34/36, shifts2/3; distinct source seeds, only legal class-position combos",initial=initial,final=final,untouched_audit=audit,epochs=len(epoch_scores),seconds=time.monotonic()-start,limitation="Synthetic geometry/source-domain classifier; not semantic ground truth on generated images; independent fixed model test remains separate.")
    print("URIA_V23_CRITIC",report,flush=True)
    return m,report
def class_objective(critic,pred,target,ids):
    logits,f=critic(pred)
    with torch.no_grad():_,truth=critic(target)
    # Moderated auxiliary semantic loss, anchored by pixel supervision; no inference use.
    ce=F.cross_entropy(logits,ids)
    return 2*torch.tanh(ce/2)+.4*F.smooth_l1_loss(f,truth)
