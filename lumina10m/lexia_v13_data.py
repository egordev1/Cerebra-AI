"""Single-response learned plan+code, balanced disjoint AST audit and fixed boundary tests."""
import random,re,itertools,hashlib,collections
from .lexia_native import LANGS,param,parse_expression,interpret,validate
from .lexia_v6_data import named,rename,RN,EN
from .lexia_v10_data import generate_tree,tree_shape,rename_tree,record,names_in,canon,code
from .lexia_v12_data import build_v12,nondegenerate,HOLD12,expression
HOLD13=HOLD12|{8009,8011,8017,8039,8053,8069}
OP={"+":"ADD","-":"SUB","*":"MUL","/":"DIV","%":"MOD","<":"LT",">":"GT","<=":"LE",">=":"GE","==":"EQ","!=":"NE","&&":"AND","||":"OR","?:":"IF"}
def trace(t):
 steps=[]
 def walk(n):
  typ,op,*a=n
  if op in ("name","literal"):return str(a[0]).lower()
  terms=[walk(k) for k in a];idx="t"+str(len(steps)+1)
  steps.append(idx+" = "+OP[op]+"("+", ".join(terms)+")")
  return idx
 last=walk(t);steps.append("RESULT = "+last)
 return "\n".join(steps)
def trace_prompt(r):
 return r["prompt"]+"\nFirst produce a short postorder operation plan using PLAN: and temporary t1, t2, etc. Use ADD/SUB/MUL/LT/GT/LE/GE/EQ/NE/AND/OR/IF. Then write CODE: followed by the entire function. Both sections required."
def trace_task(r):
 t=parse_expression(expression(r),r["args"],r["ret"])
 return dict(lang=r["lang"],kind="trace_code",args=r["args"],prompt=trace_prompt(r),answer="PLAN:\n"+trace(t)+"\nCODE:\n"+r["answer"])
def literals(t):
 if t[1]=="literal":return [t[2]] if type(t[2])==int else []
 if t[1]=="name":return []
 return sum((literals(k) for k in t[2:]),[])
def probes(t,args,seed=1313):
 rng=random.Random(seed);n=len(args);cs=literals(t)
 vals={0,1,-1,2,-2,3,-3,5,-5,7,-7,11,-11,31,-31,100,-100,715,-715}
 for c in cs:
  vals.update(x for x in (c-1,c,c+1,-c-1,-c,-c+1,2*c-1,2*c,2*c+1,c//2,c//2+1) if abs(x)<=25000)
 vals=sorted(vals)
 seen=set()
 def emit(v):
  u=tuple(v)
  if u in seen:return None
  seen.add(u);return list(u)
 # Deterministic small grids, then independently varied targeted constants.
 for v in itertools.product((-3,-1,0,1,2,5),repeat=n):
  q=emit(v)
  if q is not None:yield q
 for v in vals:
  for j in range(n):
   for base in (-1,0,1,2):
    x=[base]*n;x[j]=v;q=emit(x)
    if q is not None:yield q
 for _ in range(2400):
  v=[rng.choice(vals) if rng.random()<.8 else rng.randint(-15000,15000) for _ in args]
  q=emit(v)
  if q is not None:yield q
def mutations(t,args):
 typ,op,*k=t
 if op=="name":
  for n in args:
   if n!=k[0]:yield (typ,op,n)
  return
 if op=="literal":
  if type(k[0])==int:
   for v in {k[0]-1,k[0]+1,k[0]//10,0,1}:
    if v!=k[0] and v>=0:yield (typ,op,v)
  return
 choices=("+","-","*") if op in ("+","-","*") else ("<",">","<=",">=","==","!=") if op in ("<",">","<=",">=","==","!=") else ("&&","||") if op in ("&&","||") else ()
 for z in choices:
  if z!=op:yield (typ,z,*k)
 if op=="?:":yield (typ,op,k[0],k[2],k[1])
 if len(k)==2 and k[0][0]==k[1][0]:
  yield (typ,op,k[1],k[0])
  if k[0][0]==typ:yield k[0];yield k[1]
 for i,x in enumerate(k):
  for mut in mutations(x,args):
   kk=list(k);kk[i]=mut;yield (typ,op,*kk)
def strong_case(row):
 t=parse_expression(expression(row),row["args"],row["ret"]);args=row["args"]
 muts=list(dict.fromkeys(mutations(t,args)))
 # Existing tests retained; find additional inputs that distinguish incorrect
 # variable substitutions, truncations, operator flips and conditional swaps.
 remaining=set(range(len(muts)));covered_original=0
 def diff(v,e,idxs):
  env=dict(zip(args,v));out=set()
  for i in idxs:
   try:
    if interpret(muts[i],env)!=e:out.add(i)
   except (ValueError,KeyError):pass
  return out
 for x in row["tests"]:
  c=diff(x["args"],x["expected"],remaining);remaining-=c;covered_original+=len(c)
 possible=[];all_reachable=set()
 for v in probes(t,args):
  try:e=interpret(t,dict(zip(args,v)))
  except ValueError:continue
  hit=diff(v,e,remaining)
  if hit:possible.append((v,e,hit));all_reachable|=hit
 uncovered=set(all_reachable);extra=[]
 while uncovered and len(extra)<28:
  v,e,hit=max(possible,key=lambda q:len(q[2]&uncovered))
  if not hit&uncovered:break
  extra.append(dict(args=v,expected=e));uncovered-=hit
 # Guarantee several independently varying boundary inputs even if prior already detects mutants.
 prior={tuple(x["args"]) for x in row["tests"]+extra}
 for v in probes(t,args,seed=1319):
  if len(extra)>=8:break
  if tuple(v) in prior:continue
  try:e=interpret(t,dict(zip(args,v)))
  except ValueError:continue
  extra.append(dict(args=v,expected=e));prior.add(tuple(v))
 return dict(tests=row["tests"]+extra,original_count=len(row["tests"]),extra_count=len(extra),mutants=len(muts),original_discriminated=covered_original,extra_discriminated=len(all_reachable)-len(uncovered),undiscriminated=len(muts)-covered_original-len(all_reachable)+len(uncovered))
def build_v13():
 old,grammar,copies,aux,od,oa,nd,na,stats=build_v12()
 devold=od+nd;auditold=oa+na;prior=devold+auditold
 blocked={canon(r) for r in prior+old+grammar if r["lang"] in LANGS}
 rng=random.Random(1313);dev=[];audit=[];held=set();counts={}
 for i in range(100000):
  if len(dev)>=16 and len(audit)>=16:break
  split="dev" if i%2==0 else "audit";target=dev if split=="dev" else audit
  if len(target)>=16:continue
  n=rng.randint(2,7999)
  if n in HOLD13:continue
  arity=rng.choice([2,2,3]);args=list("abc")[:arity]
  ret="int" if counts.get((split,"int"),0)<2 else "bool"
  if counts.get((split,ret),0)>=2:continue
  t=generate_tree(rng,args,rng.choice([2,2,3]),ret,n)
  sh=tree_shape(t,args)
  if len(names_in(t))!=arity or sh in blocked or sh in held or not 12<=len(code(t))<=54:continue
  names=list(("vot_4","ner_6","qit_8") if split=="dev" else ("zav_9","mek_7","pul_5"))[:arity]
  group=[]
  for lg in LANGS:
   s=record(lg,t,args,split,"unseen_family",rng,n,i%6)
   l=record(lg,rename_tree(t,dict(zip(args,names))),names,split,"unseen_family",rng,n,i%6)
   if not s or not l or not nondegenerate(t,args,s["tests"]):break
   l["tests"]=s["tests"];validate(l["answer"],l);s["name_style"]="short";l["name_style"]="long";group.extend([s,l])
  if len(group)!=4:continue
  target.extend(group);held.add(sh);counts[(split,ret)]=counts.get((split,ret),0)+1
 assert len(dev)==16 and len(audit)==16 and not held&blocked
 for lg in LANGS:
  for s in param(8009)[2:5]:dev.append(named(lg,rename(s,("biv_4",)),RN[1],"dev","unseen_constant"))
  for s in param(8011)[2:5]:audit.append(named(lg,rename(s,("rav_9",)),RN[1],"audit","unseen_constant"))
 forbidp={r["prompt"] for r in prior+dev+audit};forbida={r["answer"] for r in prior+dev+audit}
 assert not {r["prompt"] for r in old+grammar+copies}&forbidp
 assert not {r["answer"] for r in old+grammar+copies}&forbida
 # Prior original heldout row tests are unchanged. New extra tests are separate.
 for r in dev+audit:r["strong"]=strong_case(r)
 # Diverse train-only AST traces and direct final code; model itself must generate both.
 traces=[trace_task(r) for r in rng.sample(grammar,6000)]
 assert not {r["prompt"] for r in traces}&forbidp
 return old,grammar,copies,traces,devold,auditold,dev,audit,dict(paired_novel_shapes=len(held),prior_excluded_shapes=len(blocked),trace_examples=len(traces),new_mutants=sum(r["strong"]["mutants"] for r in audit),new_mutants_discriminated=sum(r["strong"]["original_discriminated"]+r["strong"]["extra_discriminated"] for r in audit),new_extra_tests=sum(r["strong"]["extra_count"] for r in audit),original_historical_tests_preserved=True)
