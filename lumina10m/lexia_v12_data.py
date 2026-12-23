"""Disentangle exact identifier binding and semantic composition; paired heldout names."""
import random,re,json
from .lexia_native import LANGS,signature,param,parse_expression,validate,interpret
from .lexia_v6_data import named,rename,RN,EN
from .lexia_v10_data import generate_tree,tree_shape,rename_tree,record,names_in,canon,code,desc
from .lexia_v11_data import build_v11,HOLD11
HOLD12=HOLD11|{7001,7003,7013,7019,7027,7039}
def expression(row):return row["answer"].split("return",1)[1].split(";",1)[0].strip()
def prefix(row):return signature(row["lang"],row["ret"],row["args"])+" {\n    return"
def completion_prompt(row):
 return row["prompt"]+"\nThe function header is supplied. Continue after this exact prefix, writing only the remaining expression, semicolon and closing brace:\n"+prefix(row)
def nondegenerate(t,args,ts):
 env=[dict(zip(args,x["args"])) for x in ts]
 def check(n):
  typ,op,*kids=n
  if op in ("name","literal"):return True
  if len(kids)==2 and kids[0]==kids[1]:return False
  if typ=="bool" and len({interpret(n,e) for e in env})<2:return False
  if op=="?:" and not any(interpret(kids[1],e)!=interpret(kids[2],e) for e in env):return False
  return all(check(k) for k in kids)
 try:return check(t)
 except ValueError:return False
def build_v12():
 old,grammar,copies,od,oa,nd,na,_,_=build_v11()
 devold=od+nd;auditold=oa+na
 prior=devold+auditold
 blocked={canon(r) for r in prior+old+grammar if r["lang"] in LANGS}
 test_shapes={canon(r) for r in prior if r["lang"] in LANGS and r["kind"]=="unseen_family"}
 rng=random.Random(1212);dev=[];audit=[];held=set();counts={}
 # Fix the evaluation confound from V11: identical AST and native test inputs,
 # short and long names, in both C# and C++. Moderate 2/3-argument expressions.
 for attempt in range(120000):
  if len(dev)>=16 and len(audit)>=16:break
  split="dev" if attempt%2==0 else "audit";target=dev if split=="dev" else audit
  if len(target)>=16:continue
  n=rng.randint(2,6999)
  if n in HOLD12:continue
  arity=rng.choice([2,2,3]);args=list("abc")[:arity]
  ret="int" if counts.get((split,"int"),0)<2 else "bool"
  if counts.get((split,ret),0)>=2:continue
  t=generate_tree(rng,args,rng.choice([2,2,3]),ret,n)
  if len(names_in(t))!=arity:continue
  sh=tree_shape(t,args)
  if sh in blocked or sh in held or len(code(t))>54 or len(code(t))<12:continue
  simple=list("abc")[:arity]
  long=list(("bex_4","mir_6","zul_8") if split=="dev" else ("vad_9","nex_7","qor_5"))[:arity]
  group=[]
  for lg in LANGS:
   short=record(lg,rename_tree(t,dict(zip(args,simple))),simple,split,"unseen_family",rng,n,attempt%6)
   namedrow=record(lg,rename_tree(t,dict(zip(args,long))),long,split,"unseen_family",rng,n,attempt%6)
   if not short or not namedrow or not nondegenerate(rename_tree(t,dict(zip(args,simple))),simple,short["tests"]):break
   namedrow["tests"]=short["tests"]
   validate(namedrow["answer"],namedrow)
   short["name_style"]="short";namedrow["name_style"]="long"
   group.extend([short,namedrow])
  if len(group)!=4:continue
  target.extend(group);held.add(sh);counts[(split,ret)]=counts.get((split,ret),0)+1
 assert len(dev)==16 and len(audit)==16 and all(v==2 for v in counts.values()) and not held&blocked
 for lg in LANGS:
  for s in param(7001)[2:5]:dev.append(named(lg,rename(s,("lis_4",)),RN[1],"dev","unseen_constant"))
  for s in param(7003)[2:5]:audit.append(named(lg,rename(s,("dor_9",)),RN[1],"audit","unseen_constant"))
 forbidp={r["prompt"] for r in prior+dev+audit};forbida={r["answer"] for r in prior+dev+audit}
 assert not {r["prompt"] for r in old+grammar+copies}&forbidp
 assert not {r["answer"] for r in old+grammar+copies}&forbida
 # Auxiliary objectives on train rows only, never on any heldout function.
 aux=[]
 for r in rng.sample(grammar,5000):
  e=expression(r);sig=signature(r["lang"],r["ret"],r["args"])
  aux.extend([
   dict(lang=r["lang"],kind="expression_only",prompt=r["prompt"]+"\nReturn only the mathematical code expression, not the function or return keyword.",answer=e,args=r["args"]),
   dict(lang=r["lang"],kind="prefix_body",prompt=completion_prompt(r),answer=e+";\n}",args=r["args"]),
   dict(lang=r["lang"],kind="assemble_given_expression",prompt="Write the entire "+("C#" if r["lang"]=="csharp" else "C++")+" function with exact signature "+sig+" and return this expression: "+e+". Code only.",answer=r["answer"],args=r["args"]),
  ])
  tree=parse_expression(e,r["args"],r["ret"])
  kids=[t for t in tree[2:] if isinstance(t,tuple) and t[1] not in ("name","literal")]
  if kids:
   t=rng.choice(kids);sh=tree_shape(t,r["args"])
   if sh not in test_shapes and sh not in held:
    aux.append(dict(lang=r["lang"],kind="subexpression",prompt="The available parameters are "+", ".join(r["args"])+". Write only an expression for: "+desc(t,False,1)+".",answer=code(t)[1:-1],args=r["args"]))
 assert not {r["prompt"] for r in aux}&forbidp and not {r["answer"] for r in aux}&forbida
 assert len(aux)>=15000
 return old,grammar,copies,aux,devold,auditold,dev,audit,dict(paired_novel_shapes=len(held),new_dev_shapes=4,new_audit_shapes=4,paired_names_per_shape=2,prior_excluded_shapes=len(blocked),auxiliary_examples=len(aux),stratified_int_bool={"dev": [counts[("dev","int")],counts[("dev","bool")]],"audit":[counts[("audit","int")],counts[("audit","bool")]]})
