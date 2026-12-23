"""V11: training-only rollout mining, fresh structurally disjoint direct audit."""
import random,hashlib
from .lexia_native import LANGS,param
from .lexia_v6_data import named,rename,RN,EN
from .lexia_v10_data import build_v10,generate_tree,tree_shape,rename_tree,record,names_in,canon,code,HOLD10
HOLD11=HOLD10|{6007,6011,6017,6029,6037,6043}
def build_v11():
 old,grammar,copies,repair,od,oa,nd,na,stats=build_v10()
 olddev=od+nd;oldaudit=oa+na
 prior=olddev+oldaudit
 blocked={canon(r) for r in prior+old+grammar if r["lang"] in LANGS}
 blockedq={r["prompt"] for r in prior};blockeda={r["answer"] for r in prior}
 rng=random.Random(1111);dev=[];audit=[];held=set()
 for attempt in range(30000):
  if len(dev)>=12 and len(audit)>=16:break
  n=rng.choice([i for i in range(2,6010) if i not in HOLD11])
  arity=rng.choice([2,2,3,3,4]);args=list("abcd")[:arity]
  t=generate_tree(rng,args,rng.choice([2,2,3]),rng.choice(["int","bool"]),n)
  if len(names_in(t))!=arity:continue
  sh=tree_shape(t,args)
  if sh in blocked or sh in held or len(code(t))>60:continue
  split="dev" if attempt%2==0 else "audit"
  target=dev if split=="dev" else audit
  if len(target)>=(12 if split=="dev" else 16):continue
  names=list("efgh")[:arity] if attempt%3==0 else list(("nor_2","lim_4","vel_6","dep_8") if split=="dev" else ("tax_9","reb_7","lot_5","zon_3"))[:arity]
  t=rename_tree(t,dict(zip(args,names)))
  pair=[]
  for lg in LANGS:
   r=record(lg,t,names,split,"unseen_family",rng,n,attempt%6)
   if not r or r["prompt"] in blockedq or r["answer"] in blockeda:break
   pair.append(r)
  if len(pair)==2:
   target.extend(pair);held.add(sh)
 assert len(dev)==12 and len(audit)==16
 for lg in LANGS:
  for s in param(6007)[2:5]:dev.append(named(lg,rename(s,("sor_4",)),RN[1],"dev","unseen_constant"))
  for s in param(6011)[2:5]:audit.append(named(lg,rename(s,("mer_9",)),RN[1],"audit","unseen_constant"))
 forbidp={r["prompt"] for r in prior+dev+audit};forbida={r["answer"] for r in prior+dev+audit}
 assert not {r["prompt"] for r in old+grammar+copies}&forbidp
 assert not {r["answer"] for r in old+grammar+copies}&forbida
 assert not held&blocked
 # 2 separate mining phases, balanced easy/complex, native languages. No audit.
 mines=[]
 used=set()
 for stage in range(2):
  bucket=[]
  for lg in LANGS:
   short=[r for r in grammar if r["lang"]==lg and len(r["ast_shape"])<=32 and r["prompt"] not in used]
   nested=[r for r in grammar if r["lang"]==lg and len(r["ast_shape"])>32 and r["prompt"] not in used]
   replay=[r for r in old if r["lang"]==lg and r["prompt"] not in used]
   choices=rng.sample(short,24)+rng.sample(nested,12)+rng.sample(replay,12)
   for r in choices:
    assert r["prompt"] not in forbidp and r["answer"] not in forbida
    used.add(r["prompt"])
   bucket+=choices
  mines.append(bucket)
 assert len(used)==192
 return old,grammar,copies,olddev,oldaudit,dev,audit,mines,dict(fresh_novel_structures=len(held),excluded_prior_structures=len(blocked),mine_prompts=len(used),source="own train-only V8/V10 corpora, no heldout")
