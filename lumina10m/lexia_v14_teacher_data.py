"""Lexia V14 Teacher: original public synthetic bilingual/cross-language curriculum.

No private teacher material, locked audit, or external weights. Identical semantic
tasks in both prompt languages and both compatible scalar programming languages.
"""
import collections,random,re,json,hashlib
from .lexia_native import LANGS,signature,param,parse_expression,validate,interpret
from .lexia_v10_data import generate_tree,tree_shape,rename_tree,record,names_in,canon,code,desc
from .lexia_v12_data import nondegenerate,expression
from .lexia_v13_data import strong_case
from .lexia24h_data import build_long,execution_prompt,value_text

def direct_prompt(r,ru):
 t=parse_expression(expression(r),r["args"],r["ret"])
 sig=signature(r["lang"],r["ret"],r["args"]);lang="C#" if r["lang"]=="csharp" else "C++"
 if ru:return f"Напиши полную функцию {sig} на {lang}. Верни {desc(t,True,1)}. Сохрани имена аргументов. Только код."
 return f"Write the complete {lang} function {sig}. Return {desc(t,False,1)}. Preserve parameter names. Code only."
def as_lang(row,lg):
 sig=signature(lg,row["ret"],row["args"]);r=dict(row,lang=lg,answer=f"{sig} {{\n    return {expression(row)};\n}}")
 validate(r["answer"],r);return r
def pair_direct(row):
 return tuple(dict(row,prompt=direct_prompt(row,ru),prompt_language="ru" if ru else "en") for ru in (True,False))
def pair_execution(row,test):
 ans=value_text(test["expected"])
 return tuple(dict(lang=row["lang"],kind=row["kind"],prompt=execution_prompt(row,test["args"],ru),answer=ans,expected=ans,input=test["args"],source_code=row["answer"],prompt_language="ru" if ru else "en") for ru in (True,False))
def build_teacher():
 d=build_long();old=d["old"];grammar=d["grammar"];copies=d["copies"]
 olddev=d["devold"]+d["dev"];oldaudit=d["auditold"]+d["audit"]
 prior=olddev+oldaudit
 blocked={canon(r) for r in prior+old+grammar if r["lang"] in LANGS}
 held_shape={canon(r) for r in prior if r["lang"] in LANGS and r["kind"]=="unseen_family"}
 rng=random.Random(141440);dev=[];audit=[];held=set();counts={}
 # Fresh family tests: moderate integer and boolean forms; same code and test
 # cases across languages, and both instruction languages for every task.
 for i in range(150000):
  if len(dev)>=16 and len(audit)>=16:break
  split="dev" if i%2==0 else "audit";target=dev if split=="dev" else audit
  if len(target)>=16:continue
  arity=rng.choice([2,2,3]);args=list("abc")[:arity];n=rng.randint(2,9800)
  ret="int" if counts.get((split,"int"),0)<2 else "bool"
  if counts.get((split,ret),0)>=2:continue
  t=generate_tree(rng,args,rng.choice([2,2,3]),ret,n);sh=tree_shape(t,args)
  if len(names_in(t))!=arity or sh in blocked or sh in held or not 11<=len(code(t))<=47:continue
  names=args if i%3==0 else list(("tev_4","rim_6","kul_8") if split=="dev" else ("bex_9","vor_7","nup_5"))[:arity]
  tt=rename_tree(t,dict(zip(args,names)))
  r=record("csharp",tt,names,split,"unseen_family",rng,n,i%6)
  if not r or not nondegenerate(tt,names,r["tests"]):continue
  group=[]
  for lg in LANGS:
   q=as_lang(r,lg);q["strong"]=strong_case(q)
   group.extend(pair_direct(q))
  target.extend(group);held.add(sh);counts[(split,ret)]=counts.get((split,ret),0)+1
 assert len(dev)==len(audit)==16 and len(held)==8 and not held&blocked and all(x==2 for x in counts.values())
 # New unseen literal values separately; same test inputs in C#/C++ and RU/EN.
 for split,target,n,nm in (("dev",dev,10007,"jiv_4"),("audit",audit,10009,"tor_9")):
  for s in param(n)[2:5]:
   from .lexia_v6_data import named,rename,RN
   r=named("csharp",rename(s,(nm,)),RN[1],split,"unseen_constant")
   for lg in LANGS:
    q=as_lang(r,lg);q["strong"]=strong_case(q);target.extend(pair_direct(q))
 assert len(dev)==len(audit)==28
 forbidp={r["prompt"] for r in prior+dev+audit};forbida={r["answer"] for r in prior+dev+audit}
 assert not {r["prompt"] for r in old+grammar+copies}&forbidp
 assert not {r["answer"] for r in old+grammar+copies}&forbida
 # Use only old train-only families; no heldout reference code or instruction.
 # Every source is paired in both native languages and both spoken languages.
 sources=[r for r in grammar if r["lang"]=="csharp" and len(expression(r))<=47 and len(r["args"])<=3]
 sources+=rng.sample([r for r in old if r["lang"]=="csharp"],min(2500,sum(r["lang"]=="csharp" for r in old)))
 rng.shuffle(sources)
 direct=[];execution=[];contrast=[];refs=[];seen=set()
 for r in sources:
  if len(refs)>=4200:break
  sh=canon(r)
  if sh in held_shape or sh in held:continue
  try:
   variants=[as_lang(r,lg) for lg in LANGS]
   pairs=[pair_direct(q) for q in variants]
  except (ValueError,KeyError,IndexError):continue
  if any(q["answer"] in forbida or q["prompt"] in forbidp for pair in pairs for q in pair):continue
  key=tuple(q["answer"] for q in variants)
  if key in seen:continue
  seen.add(key);direct.extend(pairs);refs.extend(variants)
  # Select two different actual outcomes when present, then identical translates
  # for each. Both labels occur in both prompt languages.
  ts=list(r["tests"]);rng.shuffle(ts)
  first=ts[0];second=next((x for x in ts if x["expected"]!=first["expected"]),None)
  selected=[first]+([second] if second else [])
  for q in variants:
   ep=[pair_execution(q,x) for x in selected];execution.extend(ep)
   if len(ep)==2:
    for li in range(2):contrast.append((ep[0][li],ep[1][li]))
 assert len(refs)>=3000 and len(direct)==len(refs)
 assert not {q["prompt"] for pair in direct+execution for q in pair}&forbidp
 assert not {q["answer"] for pair in direct for q in pair}&forbida
 assert not {q["source_code"] for pair in execution for q in pair}&forbida
 def exec_diag(rows):
  pairs=[]
  for r in rows:
   if r["prompt_language"]!="ru":continue
   ts=r["strong"]["tests"];a=ts[0];b=next((x for x in ts if x["expected"]!=a["expected"]),None)
   assert b is not None
   for x in (a,b):pairs.append(pair_execution(r,x))
  return pairs
 exdev=exec_diag(dev);exaudit=exec_diag(audit)
 # Training and audit: Russian and English have exactly identical label counts.
 def balanced(pairs):
  assert all(a["answer"]==b["answer"] and a["prompt_language"]=="ru" and b["prompt_language"]=="en" for a,b in pairs)
  by={lg:collections.Counter(q["answer"] for pair in pairs for q in pair if q["prompt_language"]==lg) for lg in ("ru","en")}
  assert by["ru"]==by["en"]
  return {lg:dict(c) for lg,c in by.items()}
 balanced(execution);dev_counts=balanced(exdev);audit_counts=balanced(exaudit)
 stats=dict(direct_bilingual_pairs=len(direct),execution_bilingual_pairs=len(execution),same_language_counterfactual_pairs=len(contrast),paired_native_sources=len(refs),old_replay=len(old),copy_anchors=len(copies),fresh_structures=8,prior_structures_excluded=len(blocked),fresh_audit_direct=len(audit),fresh_execution_pairs=len(exaudit),audit_boolean_counts={l:{k:v for k,v in c.items() if k in ("true","false")} for l,c in audit_counts.items()},dev_boolean_counts={l:{k:v for k,v in c.items() if k in ("true","false")} for l,c in dev_counts.items()},new_extra_tests=sum(r["strong"]["extra_count"] for r in audit))
 return dict(old=old,copies=copies,direct=direct,execution=execution,contrast=contrast,refs=refs,devold=olddev,auditold=oldaudit,dev=dev,audit=audit,execdev=exdev,exaudit=exaudit,stats=stats)
