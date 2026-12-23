"""Typed recursive expression curriculum, disjoint structural evaluation, and verified repair tasks."""
import collections,hashlib,json,random,re,string
from .lexia_native import LANGS,signature,param,parse_expression,interpret,validate
from .lexia_v6_data import named,RN,EN,NAMESETS,rename
from .lexia_v9_data import build_v9,HOLD9
HOLD10=HOLD9|{5003,5009,5021,5023,5039,5051}
ARITH=("+","-","*")
CMP=("<",">","<=",">=","==","!=")
BOOL=("&&","||")
COMM={"+","*","==","!=","&&","||"}
def tree_shape(t,args):
 typ,op,*a=t
 if op=="name":return "$"+str(args.index(a[0]))
 if op=="literal":return "K"
 kids=[tree_shape(k,args) for k in a]
 if op in COMM:kids.sort()
 return op+"("+",".join(kids)+")"
def canon(row):
 expr=row["answer"].split("return",1)[1].split(";",1)[0]
 return tree_shape(parse_expression(expr,row["args"],row["ret"]),row["args"])
def code(t):
 typ,op,*a=t
 if op=="name":return a[0]
 if op=="literal":return str(a[0]).lower()
 if op=="?:":return "("+code(a[0])+" ? "+code(a[1])+" : "+code(a[2])+")"
 if len(a)==1:return "("+op+code(a[0])+")"
 return "("+code(a[0])+" "+op+" "+code(a[1])+")"
def desc(t,ru,variant=0):
 typ,op,*a=t
 if op in ("name","literal"):return str(a[0])
 q=[desc(k,ru,variant) for k in a]
 if ru:
  forms={"+":("сумма ({0}) и ({1})","({0}) плюс ({1})"),"-":("разность ({0}) минус ({1})","({0}) минус ({1})"),"*":("произведение ({0}) и ({1})","({0}) умножить на ({1})"),"<":("({0}) меньше ({1})","({0}) строго ниже ({1})"),">":("({0}) больше ({1})","({0}) строго выше ({1})"),"<=":("({0}) не больше ({1})","({0}) меньше либо равно ({1})"),">=":("({0}) не меньше ({1})","({0}) больше либо равно ({1})"),"==":("({0}) равно ({1})","({0}) совпадает с ({1})"),"!=":("({0}) не равно ({1})","({0}) отличается от ({1})"),"&&":("верны оба условия: ({0}) и ({1})","({0}) и одновременно ({1})"),"||":("верно хотя бы одно из условий: ({0}) или ({1})","({0}) либо ({1})"),"?:":("если ({0}), то ({1}), иначе ({2})","при условии ({0}) верни ({1}); в противном случае ({2})")}
 else:
  forms={"+":("sum of ({0}) and ({1})","({0}) plus ({1})"),"-":("difference of ({0}) and ({1})","({0}) minus ({1})"),"*":("product of ({0}) and ({1})","({0}) multiplied by ({1})"),"<":("({0}) is less than ({1})","({0}) is strictly below ({1})"),">":("({0}) exceeds ({1})","({0}) is greater than ({1})"),"<=":("({0}) is at most ({1})","({0}) is less than or equal to ({1})"),">=":("({0}) is at least ({1})","({0}) is greater than or equal to ({1})"),"==":("({0}) equals ({1})","({0}) is equal to ({1})"),"!=":("({0}) differs from ({1})","({0}) is not equal to ({1})"),"&&":("both conditions hold: ({0}) and ({1})","({0}) and also ({1})"),"||":("at least one holds: ({0}) or ({1})","({0}) or ({1})"),"?:":("if ({0}), return ({1}), otherwise ({2})","return ({1}) when ({0}); otherwise ({2})")}
 return forms[op][variant%2].format(*q)
def generate_tree(rng,names,depth,ret,num):
 def leaf():
  return ("int","literal",num) if rng.random()<.17 else ("int","name",rng.choice(names))
 def integer(d):
  if d<=0:return leaf()
  if d>=2 and rng.random()<.18:return ("int","?:",boolean(d-1),integer(d-1),integer(d-1))
  return ("int",rng.choice(ARITH),integer(d-1),integer(d-1 if rng.random()<.3 else 0))
 def boolean(d):
  if d>=2 and rng.random()<.35:return ("bool",rng.choice(BOOL),boolean(d-1),boolean(d-1))
  return ("bool",rng.choice(CMP),integer(max(d-1,0)),integer(max(d-2,0)))
 return integer(depth) if ret=="int" else boolean(depth)
def names_in(t):
 if t[1]=="name":return {t[2]}
 if t[1]=="literal":return set()
 return set().union(*(names_in(k) for k in t[2:]))
def rename_tree(t,m):
 if t[1]=="name":return (t[0],t[1],m[t[2]])
 if t[1]=="literal":return t
 return (t[0],t[1],*(rename_tree(k,m) for k in t[2:]))
def evals(t,args,rng,num):
 fixed=[[-5,2,9,-3],[1,2,3,4],[0,0,0,0],[9,9,9,9],[num,1,-num,2],[7,-3,4,-2],[-1,0,1,-2]]
 values=[x[:len(args)] for x in fixed]+[[rng.randint(-12,12) for _ in args] for _ in range(5)]
 out=[]
 for x in values:
  try:v=interpret(t,dict(zip(args,x)))
  except ValueError:continue
  out.append(dict(args=x,expected=v))
 if len(out)<9 or len({x["expected"] for x in out})<2:return None
 return out
def record(lg,t,args,split,kind,rng,num,style):
 fmt=RN[style%3] if style%2==0 else EN[style%3]
 sig=signature(lg,t[0],args);ru=fmt in RN
 prompt=fmt.format(lang="C#" if lg=="csharp" else "C++",sig=sig,desc=desc(t,ru,style//2))
 # Remove redundant outermost parentheses only: expression semantics unchanged.
 answer=f"{sig} {{\n    return {code(t)[1:-1]};\n}}"
 tests=evals(t,args,rng,num)
 if tests is None:return None
 sh=tree_shape(t,args)
 row=dict(lang=lg,family="ast10_"+hashlib.sha256(sh.encode()).hexdigest()[:16],split=split,kind=kind,ret=t[0],args=list(args),prompt=prompt,answer=answer,tests=tests,ast_shape=sh)
 validate(answer,row);return row
def mutation(t,rng):
 typ,op,*a=t
 if op in ARITH+BOOL+CMP:
  choices=ARITH if op in ARITH else BOOL if op in BOOL else CMP
  return (typ,rng.choice([z for z in choices if z!=op]),*a)
 if op=="?:":return (typ,op,a[0],a[2],a[1])
 return None
def repair(lg,r,t,rng):
 wrong=mutation(t,rng)
 if wrong is None:return None
 sig=signature(lg,r["ret"],r["args"]);wrong_code=f"{sig} {{\n    return {code(wrong)[1:-1]};\n}}"
 try:validate(wrong_code,r)
 except ValueError:return None
 for x in r["tests"]:
  actual=interpret(wrong,dict(zip(r["args"],x["args"])))
  if actual!=x["expected"]:
   item=dict(r);item["kind"]="repair";item["wrong_code"]=wrong_code;item["failing_case"]=dict(args=x["args"],expected=x["expected"],actual=actual)
   item["prompt"]=r["prompt"]+"\nPrevious incorrect code:\n"+wrong_code+"\nFailing input: "+json.dumps(x["args"])+". Expected "+str(x["expected"]).lower()+", got "+str(actual).lower()+". Correct the full function. Code only."
   return item
 return None
def build_v10():
 replay,old9,copies,_,od,oa,nd,na=build_v9()
 devold=od+nd; auditold=oa+na
 allprior=devold+auditold
 old_forbidden={canon(r) for r in allprior if r["lang"] in LANGS and r["kind"]=="unseen_family"}
 previous={canon(r) for r in replay+old9 if r["lang"] in LANGS}
 held_prompts={r["prompt"] for r in allprior};held_answers={r["answer"] for r in allprior}
 rng=random.Random(1010);nums=[i for i in range(2,5100) if i not in HOLD10]
 tr=[];repairs=[];dev=[];audit=[];seen=set();train_shapes=set();dev_shapes=set();audit_shapes=set()
 # Generate independent canonical structures. SHA determines train/dev/audit partition
 # before selecting task text or names. Held-out families include simple and named probes.
 for attempt in range(130000):
  if len(tr)>=9000 and len(dev)>=12 and len(audit)>=16 and len(repairs)>=1000:break
  n=rng.choice(nums);arity=rng.choice([2,2,3,3,4]);args=list("abcd")[:arity]
  d=rng.choice([2,2,3]);ret=rng.choice(["int","bool"])
  t=generate_tree(rng,args,d,ret,n)
  used=names_in(t)
  if len(used)!=arity:continue
  sh=tree_shape(t,args)
  if sh in old_forbidden:continue
  bucket=int(hashlib.sha256(sh.encode()).hexdigest()[:8],16)%11
  split="dev" if bucket==0 else "audit" if bucket==1 else "train"
  if split!="train":
   target=dev if split=="dev" else audit;shape_set=dev_shapes if split=="dev" else audit_shapes
   if sh in previous or sh in shape_set or len(target)>=(12 if split=="dev" else 16):continue
   # Keep fresh structures moderately short; long-variable variants still independent.
   if len(code(t))>65:continue
   if attempt%2==0:names=list("jklm")[:arity]
   else:names=list(("dax_8","vel_6","mip_4","ron_2") if split=="dev" else ("siv_7","xel_5","mur_3","dop_9"))[:arity]
  else:
   if len(tr)>=9000:continue
   names=args if attempt%3==0 else list(rng.choice(NAMESETS)[:arity]) if attempt%3==1 else ["n"+''.join(rng.choice(string.ascii_lowercase) for _ in range(2))+str(i) for i in range(arity)]
  t=rename_tree(t,dict(zip(args,names)))
  pair=[]
  for lg in LANGS:
   row=record(lg,t,names,split,"unseen_family" if split!="train" else "typed_ast",rng,n,attempt%6)
   if row is None or row["prompt"] in held_prompts or row["answer"] in held_answers or (row["prompt"],row["answer"]) in seen:break
   pair.append(row)
  if len(pair)!=2:continue
  for r in pair:seen.add((r["prompt"],r["answer"]))
  if split=="train":
   tr.extend(pair);train_shapes.add(sh)
   if attempt%3==0 and len(repairs)<1600:
    for r in pair:
     rr=repair(r["lang"],r,t,rng)
     if rr:
      wrongshape=tree_shape(parse_expression(rr["wrong_code"].split("return",1)[1].split(";",1)[0],rr["args"],rr["ret"]),rr["args"])
      if wrongshape not in old_forbidden and int(hashlib.sha256(wrongshape.encode()).hexdigest()[:8],16)%11 not in (0,1):repairs.append(rr)
  else:
   target.extend(pair);shape_set.add(sh)
 assert len(tr)>=8000 and len(dev)>=12 and len(audit)>=16 and len(repairs)>=1000,(len(tr),len(dev),len(audit),len(repairs))
 # Add untouched four-digit constant probes separately (new names/numbers).
 for lg in LANGS:
  for s in param(5003)[2:5]:dev.append(named(lg,rename(s,("fez_6",)),RN[1],"dev","unseen_constant"))
  for s in param(5009)[2:5]:audit.append(named(lg,rename(s,("zun_7",)),RN[1],"audit","unseen_constant"))
 assert not (train_shapes&dev_shapes or train_shapes&audit_shapes or dev_shapes&audit_shapes or (dev_shapes|audit_shapes)&previous or train_shapes&old_forbidden)
 blocked_p={r["prompt"] for r in allprior+dev+audit};blocked_a={r["answer"] for r in allprior+dev+audit}
 assert not {r["prompt"] for r in replay+tr+repairs+copies}&blocked_p
 assert not {r["answer"] for r in replay+tr+repairs+copies}&blocked_a
 stats=dict(train_shapes=len(train_shapes),heldout_dev_shapes=len(dev_shapes),heldout_audit_shapes=len(audit_shapes),prior_excluded_shapes=len(old_forbidden),prior_train_shapes=len(previous),split="sha256(canonical typed AST with commutative normalization) modulo 11",repair_count=len(repairs))
 return replay,tr,copies,repairs,devold,auditold,dev,audit,stats
