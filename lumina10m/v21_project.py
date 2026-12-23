"""V21 partial fine-tuning and one-sided gradient conflict projection, training only.
No new model parameter or inference code.
"""
import json,random,hashlib
from pathlib import Path
import torch
from torch.nn import functional as F
from .model import Model
from .tokenizer import ByteBPE,PAD
from .train import sha,model_hash,encode_dialog
from .continue_training import collate,load_previous
from .v18_train import strong_anchor
from .v6_train import answer_loss
from .v19_objectives import prompt
def freeze_lower(m):
 for name,p in m.named_parameters():
  frozen=name.startswith("embed.") or name.startswith("pos.") or any(name.startswith(f"blocks.{i}.") for i in range(3))
  p.requires_grad_(not frozen)
 return [p for p in m.parameters() if p.requires_grad]
def frozen_hash(m):
 h=hashlib.sha256()
 for name,p in sorted(m.named_parameters()):
  if not p.requires_grad:
   h.update(name.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def projected_update(m,opt,task,keep,params):
 # Preserve the second objective to first order. Project only the conflicting
 # component of the task gradient; add weighted preservation gradient.
 gt=torch.autograd.grad(task,params,allow_unused=False)
 gk=torch.autograd.grad(keep,params,allow_unused=False)
 dot=sum((a.detach()*b.detach()).sum() for a,b in zip(gt,gk))
 kn=sum((b.detach()*b.detach()).sum() for b in gk)
 tn=sum((a.detach()*a.detach()).sum() for a in gt)
 if not all(torch.isfinite(v) for v in (dot,kn,tn)):raise FloatingPointError("Nonfinite gradient")
 coeff=(dot/kn.clamp_min(1e-20)).clamp(max=0)
 pg=[a.detach()-coeff*b.detach() for a,b in zip(gt,gk)]
 projected_dot=sum((a*b.detach()).sum() for a,b in zip(pg,gk))
 if float(projected_dot)<-max(1e-4,abs(float(dot))*1e-5):raise FloatingPointError("Incorrect projection")
 opt.zero_grad(set_to_none=True)
 for p,a,b in zip(params,pg,gk):p.grad=(.6*a+.4*b.detach()).clone()
 norm=torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True);opt.step()
 return dict(raw_dot=float(dot),projected_dot=float(projected_dot),keep_norm=float(kn.sqrt()),task_norm=float(tn.sqrt()),gradient_norm=float(norm),conflict=bool(dot<0))
def smoke(directory,anchor_path,dialogues):
 torch.set_num_threads(2);torch.manual_seed(2100);r=random.Random(2100)
 d=Path(directory);tok=ByteBPE.load(d/"tokenizer.json");th=sha(d/"tokenizer.json");m=Model();anchor=Model()
 assert sha(d/"diagnostic-dev.pt")=="45227988648604742e91beb46ebd6ea8579bd4a8cec82bed994194fa8c45ca0e"
 ck=load_previous(d/"diagnostic-dev.pt",th,"dialog");m.load_state_dict(ck["weights"]);assert model_hash(m)=="cc4764e7fe48327b607f878195b0c309996e3cbf1770737c21261da5f87ad331";del ck
 assert sha(Path(anchor_path))=="79c6d8b41aca5a0f764a4cdb3952898c6e56fa4d672925c5c802b8f6376ee80b"
 ck=load_previous(Path(anchor_path),th,"dialog");anchor.load_state_dict(ck["weights"]);assert model_hash(anchor)=="efc8838c876c380999a34ca2bfb74dbcd587029eb2cb3578578800c85440075c";del ck
 anchor.eval();anchor.requires_grad_(False)
 params=freeze_lower(m);fh=frozen_hash(m);before=model_hash(m);total=sum(p.numel() for p in m.parameters());trainable=sum(p.numel() for p in params)
 assert total==10105920 and 0<trainable<total
 q=[json.loads(l) for l in open(d/"qa-v19.jsonl")];qa=[encode_dialog(tok,[(prompt(x),x["answer"])]) for x in q if x["split"]=="train"];qa=[x for x in qa if x]
 dd=json.load(open(dialogues));keep=[encode_dialog(tok,v) for k,ds in dd.items() if k in ("address","social","identity","context","new_followup") for v in ds];keep=[x for x in keep if x]
 assert qa and keep
 opt=torch.optim.AdamW(params,lr=5e-6);out=[]
 for i in range(16):
  x,y=collate(r.sample(qa,3));ax,ay=collate(r.sample(keep,3));m.train()
  task=answer_loss(m,x,y);preserve=strong_anchor(m,anchor,ax,ay)
  z=projected_update(m,opt,task,preserve,params);out.append(z)
  if z["conflict"] and z["raw_dot"]<-1e-7:break
 assert any(z["conflict"] and z["raw_dot"]<-1e-7 for z in out),out
 assert frozen_hash(m)==fh and model_hash(m)!=before
 print("V21_REAL_PROJECTION_SMOKE",json.dumps(dict(total=total,trainable=trainable,frozen_hash=fh,frozen_preserved=True,updated=True,step_count=len(out),steps=out),ensure_ascii=False),flush=True)
if __name__=="__main__":
 import sys
 smoke(*sys.argv[1:])

