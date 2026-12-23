"""Original train-only executable semantics curriculum for Lexia 24h Experimental."""
import random,json,hashlib,collections
from .lexia_native import LANGS,param,signature,parse_expression,interpret,validate
from .lexia_v6_data import named,rename,RN,EN
from .lexia_v10_data import generate_tree,tree_shape,rename_tree,record,names_in,canon,code,desc
from .lexia_v12_data import nondegenerate,HOLD12
from .lexia_v13_data import build_v13,strong_case,expression,HOLD13
HOLD=HOLD13|{9001,9007,9011,9013,9029,9041}
def value_text(x):return str(x).lower() if type(x)==bool else str(x)
def execution_prompt(r,inputs,ru=False):
 bindings=", ".join(f"{k} = {v}" for k,v in zip(r["args"],inputs))
 if ru:return "Определи точный результат выполнения этой функции при указанных аргументах. Верни только целое число или true/false.\n"+r["answer"]+"\nАргументы: "+bindings
 return "What exact value does this function return for the specified inputs? Output only the integer or true/false.\n"+r["answer"]+"\nInputs: "+bindings
def execution_examples(r,rng,n=4):
 results=[];seen=set();tests=list(r["tests"]);rng.shuffle(tests)
 for t in tests:
  if len(results)>=n:break
  val=t["expected"]
  if (tuple(t["args"]),val) in seen:continue
  seen.add((tuple(t["args"]),val))
  results.append(dict(lang=r["lang"],kind="execute",prompt=execution_prompt(r,t["args"],ru=rng.random()<.5),answer=value_text(val),input=t["args"],expected=val,source_code=r["answer"]))
 return results
def describe_row(r,ru):
 t=parse_expression(expression(r),r["args"],r["ret"])
 return dict(lang=r["lang"],kind="inverse_description",prompt=("Объясни коротко, какое вычисление возвращает эта функция. Не пиши код.\n" if ru else "Describe the exact returned computation in concise natural language; do not write code.\n")+r["answer"],answer=desc(t,ru,1),args=r["args"])
def paraphrase_row(r,ru):
 t=parse_expression(expression(r),r["args"],r["ret"])
 sig=signature(r["lang"],r["ret"],r["args"]);lg="C#" if r["lang"]=="csharp" else "C++"
 prompt=(f"{lg}: реализуй {sig}. Верни {desc(t,True,1)}. Только полный код." if ru else f"{lg}: implement {sig}. Return {desc(t,False,1)}. Complete code only.")
 return dict(r,prompt=prompt,kind="direct_paraphrase")
def build_long():
 old,grammar,copies,_,od,oa,nd,na,_=build_v13()
 devold=od+nd;auditold=oa+na;prior=devold+auditold
 blocked={canon(r) for r in prior+old+grammar if r["lang"] in LANGS}
 rng=random.Random(24240);dev=[];audit=[];held=set();counts={}
 for i in range(150000):
  if len(dev)>=24 and len(audit)>=24:break
  split="dev" if i%2==0 else "audit";target=dev if split=="dev" else audit
  if len(target)>=24:continue
  n=rng.randint(2,8999)
  if n in HOLD:continue
  arity=rng.choice([2,2,3]);args=list("abc")[:arity]
  ret="int" if counts.get((split,"int"),0)<3 else "bool"
  if counts.get((split,ret),0)>=3:continue
  t=generate_tree(rng,args,rng.choice([2,2,3]),ret,n);sh=tree_shape(t,args)
  if len(names_in(t))!=arity or sh in blocked or sh in held or not 12<=len(code(t))<=54:continue
  names=list(("kor_4","tin_6","lun_8") if split=="dev" else ("vez_9","nir_7","pul_3"))[:arity]
  group=[]
  for lg in LANGS:
   s=record(lg,t,args,split,"unseen_family",rng,n,i%6)
   l=record(lg,rename_tree(t,dict(zip(args,names))),names,split,"unseen_family",rng,n,i%6)
   if not s or not l or not nondegenerate(t,args,s["tests"]):break
   l["tests"]=s["tests"];validate(l["answer"],l);s["name_style"]="short";l["name_style"]="long";group.extend([s,l])
  if len(group)!=4:continue
  target.extend(group);held.add(sh);counts[(split,ret)]=counts.get((split,ret),0)+1
 assert len(dev)==24 and len(audit)==24 and not held&blocked
 for lg in LANGS:
  for s in param(9001)[2:5]:dev.append(named(lg,rename(s,("riz_4",)),RN[1],"dev","unseen_constant"))
  for s in param(9007)[2:5]:audit.append(named(lg,rename(s,("mon_9",)),RN[1],"audit","unseen_constant"))
 for r in dev+audit:r["strong"]=strong_case(r)
 heldp={r["prompt"] for r in prior+dev+audit};helda={r["answer"] for r in prior+dev+audit}
 assert not {r["prompt"] for r in old+grammar+copies}&heldp and not {r["answer"] for r in old+grammar+copies}&helda
 # Use only preexisting train-only references; no audit code, text or outcomes.
 native=[r for r in old if r["lang"] in LANGS]
 # Diverse actual reference code, original grammar plus sampled old simpler functions.
 sources=grammar+rng.sample(native,min(6000,len(native)))
 exe=[];pairs=[];inverse=[];paraphrases=[]
 for r in sources:
  es=execution_examples(r,rng,4)
  exe.extend(es)
  candidates=[(a,b) for a in es for b in es if a["expected"]!=b["expected"]]
  if candidates:
   a,b=rng.choice(candidates);pairs.append((a,b))
  try:inverse.append(describe_row(r,ru=rng.random()<.5))
  except (KeyError,IndexError,ValueError):pass # old /% or unary unsupported by verbalizer
  if r["kind"]=="typed_ast":
   rr=paraphrase_row(r,ru=rng.random()<.5)
   if rr["prompt"] not in heldp and rr["answer"] not in helda:paraphrases.append(rr)
 assert not {e["source_code"] for e in exe}&helda
 assert not {r["prompt"] for r in exe+inverse+paraphrases}&heldp
 assert not {r["answer"] for r in paraphrases}&helda
 # Distinct execution diagnostics from new audit tasks; exact outputs checked, no inference solver.
 def execdiag(rows):
  out=[]
  for r in rows:
   ts=r["strong"]["tests"]
   if r["ret"]=="bool":
    a=next((x for x in ts if x["expected"] is True),None);b=next((x for x in ts if x["expected"] is False),None)
    selected=[x for x in (a,b) if x]
   else:selected=[ts[0],next(x for x in ts if x["expected"]!=ts[0]["expected"])]
   for i,t in enumerate(selected):out.append(dict(lang=r["lang"],kind=r["kind"],name_style=r.get("name_style","constant"),prompt=execution_prompt(r,t["args"],ru=i%2==0),expected=value_text(t["expected"]),source_code=r["answer"],input=t["args"]))
  return out
 stats=dict(execution_examples=len(exe),counterfactual_execution_pairs=len(pairs),inverse_description_examples=len(inverse),direct_paraphrases=len(paraphrases),direct_grammar=len(grammar),old_replay=len(old),fresh_novel_shapes=len(held),excluded_prior_structures=len(blocked),new_audit_extra_tests=sum(r["strong"]["extra_count"] for r in audit),new_audit_mutants=sum(r["strong"]["mutants"] for r in audit),new_audit_discriminated=sum(r["strong"]["original_discriminated"]+r["strong"]["extra_discriminated"] for r in audit),source="own train-only native scalar functions; outputs computed via restricted AST interpreter and stratified actual compiled native preflight")
 return dict(old=old,grammar=grammar,paraphrases=paraphrases,copies=copies,execution=exe,execution_pairs=pairs,inverse=inverse,devold=devold,auditold=auditold,dev=dev,audit=audit,execution_dev=execdiag(dev),execution_audit=execdiag(audit),native_preflight=rng.sample(sources,128),stats=stats)
def data_hash(d):
 h=hashlib.sha256()
 for k in sorted(d):
  h.update(k.encode());h.update(json.dumps(d[k],ensure_ascii=False,sort_keys=True,separators=(",",":")).encode())
 return h.hexdigest()
