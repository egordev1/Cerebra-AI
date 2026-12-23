"""V22 function-preserving depth expansion; no external model; training only."""
import hashlib,json,random,resource
from pathlib import Path
import torch
from .model import Model,CONFIG
from .tokenizer import ByteBPE,PAD
from .train import sha,model_hash,encode_dialog
from .continue_training import collate,load_previous
from .v6_train import answer_loss
from .v18_train import strong_anchor
from .v19_objectives import prompt
from .v21_project import projected_update
GROWN=dict(CONFIG,layers=15)
OLD_TO_NEW={i:2*i for i in range(7)}
NEW_BLOCKS=(1,3,5,7,9,11,13,14)
def map_name(name):
 if name.startswith("blocks."):
  _,s,rest=name.split(".",2);i=int(s)
  return f"blocks.{15 if i==7 else OLD_TO_NEW[i]}.{rest}"
 return name
def original_hash(m):
 h=hashlib.sha256()
 # Compare parent names and bytes with no relabeling ambiguity.
 original_names=[]
 for n,p in m.named_parameters():
  if n.startswith("blocks."):
   _,s,rest=n.split(".",2);i=int(s)
   if i in NEW_BLOCKS:continue
   old=7 if i==15 else i//2
   original_names.append((f"blocks.{old}.{rest}",p))
  else:original_names.append((n,p))
 for n,p in sorted(original_names,key=lambda x:x[0]):
  h.update(n.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def parent_hash(m):
 h=hashlib.sha256()
 for n,p in sorted(m.named_parameters()):
  h.update(n.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def expand(parent,seed=220022):
 assert parent.config==CONFIG
 torch.manual_seed(seed);m=Model(GROWN)
 with torch.no_grad():
  sd=m.state_dict()
  for name,v in parent.state_dict().items():
   dest=map_name(name);assert sd[dest].shape==v.shape;sd[dest].copy_(v)
  for i in NEW_BLOCKS:
   b=m.blocks[i]
   b.proj.weight.zero_();b.proj.bias.zero_()
   b.ff[-1].weight.zero_();b.ff[-1].bias.zero_()
  m.load_state_dict(sd)
 for name,p in m.named_parameters():
  p.requires_grad_(name.startswith("blocks.") and int(name.split(".")[1]) in NEW_BLOCKS)
 assert original_hash(m)==parent_hash(parent)
 return m
@torch.no_grad()
def parity(parent,grown,tok):
 parent.eval();grown.eval();ids=[torch.randint(4,CONFIG["vocab"],(1,n),generator=torch.Generator().manual_seed(2200+n)) for n in (1,32,128,512)]
 for s in ("Привет! Как тебя зовут?","Даны два предмета, красный и синий. Какой цвет указан первым?","Объясни, чем занимается языковая модель."):
  ids.append(torch.tensor([tok.encode(s)],dtype=torch.long))
 report=[]
 for x in ids:
  a=parent(x);b=grown(x);delta=(a-b).abs().max().item();same=torch.equal(a,b) and a.cpu().contiguous().numpy().tobytes()==b.cpu().contiguous().numpy().tobytes()
  assert same and delta==0,(x.shape,delta)
  report.append(dict(tokens=x.shape[1],exact=same,max_abs=delta))
 return report
def grown_checkpoint(path,m,opt,metadata):
 temp=path.with_suffix(".tmp")
 torch.save(dict(format="lumina-depth-v1",weights=m.state_dict(),optimizer=opt.state_dict(),config=GROWN,**metadata),temp);temp.replace(path)
def grown_load(path,tok_hash):
 ck=torch.load(path,map_location="cpu",weights_only=True)
 assert ck["format"]=="lumina-depth-v1" and ck["config"]==GROWN and ck["tokenizer_sha256"]==tok_hash
 return ck
def smoke(directory,anchor_path,dialogues):
 torch.set_num_threads(2);r=random.Random(2200)
 d=Path(directory);tok=ByteBPE.load(d/"tokenizer.json");th=sha(d/"tokenizer.json");parent=Model();anchor=Model()
 assert sha(d/"diagnostic-dev.pt")=="45227988648604742e91beb46ebd6ea8579bd4a8cec82bed994194fa8c45ca0e"
 ck=load_previous(d/"diagnostic-dev.pt",th,"dialog");parent.load_state_dict(ck["weights"]);assert model_hash(parent)=="cc4764e7fe48327b607f878195b0c309996e3cbf1770737c21261da5f87ad331";del ck
 assert sha(Path(anchor_path))=="79c6d8b41aca5a0f764a4cdb3952898c6e56fa4d672925c5c802b8f6376ee80b"
 ck=load_previous(Path(anchor_path),th,"dialog");anchor.load_state_dict(ck["weights"]);assert model_hash(anchor)=="efc8838c876c380999a34ca2bfb74dbcd587029eb2cb3578578800c85440075c";del ck
 anchor.eval();anchor.requires_grad_(False)
 m=expand(parent);pa=parity(parent,m,tok);oh=original_hash(m);before=model_hash(m);params=[p for p in m.parameters() if p.requires_grad];N=sum(p.numel() for p in m.parameters());nt=sum(p.numel() for p in params)
 assert N>18000000 and N<21000000 and nt==N-10105920
 q=[json.loads(l) for l in open(d/"qa-v19.jsonl")];qa=[encode_dialog(tok,[(prompt(x),x["answer"])]) for x in q if x["split"]=="train"];qa=[x for x in qa if x]
 dd=json.load(open(dialogues));keep=[encode_dialog(tok,v) for k,ds in dd.items() if k in ("address","social","identity","context","new_followup") for v in ds];keep=[x for x in keep if x]
 assert qa and keep
 opt=torch.optim.AdamW(params,lr=1.0e-5);rr=[]
 for i in range(3):
  x,y=collate(r.sample(qa,3));ax,ay=collate(r.sample(keep,3));m.train()
  task=answer_loss(m,x,y);preserve=strong_anchor(m,anchor,ax,ay)
  z=projected_update(m,opt,task,preserve,params);rr.append(z)
 assert original_hash(m)==oh and model_hash(m)!=before
 for i in NEW_BLOCKS:assert m.blocks[i].proj.weight.detach().abs().max().item()>0
 print("V22_REAL_GROWTH_SMOKE",json.dumps(dict(parent_parameters=10105920,grown_parameters=N,trainable=nt,original_hash=oh,original_preserved=True,parity=pa,steps=rr,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),ensure_ascii=False),flush=True)
if __name__=="__main__":
 import sys
 smoke(*sys.argv[1:])

