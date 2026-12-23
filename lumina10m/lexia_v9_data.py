"""Counterfactual semantic curriculum, preserving all previous disjoint audits."""
import collections,random,re,string,itertools,difflib
from .lexia_native import LANGS,param,specs as simple
from .lexia_v3_data import train_specs
from .lexia_v4_data import specs
from .lexia_v6_data import named,rename,RN,EN,NAMESETS
from .lexia_v8_data import build_v8,HOLD8
HOLD9=HOLD8|{4013,4019,4093,4099,4127,4133}
DEV=(("u","v","w","z"),("delta_8","theta_6","gamma_4","beta_2"))
AUD=(("r","s","t","q"),("nord_8","klem_6","vrax_4","zen_2"))
def probes(n,dev):
 p=[[1,2,3],[9,2,3],[-5,2,9],[0,0,0],[7,-3,4],[3,3,3],[n,1,-n]]
 t=[[1,2,3,4],[-5,2,9,-3],[0,0,0,0],[4,2,7,5],[n,1,-n,2],[9,9,9,9],[7,-3,4,-2]]
 if dev:return [
 ("v9_sum_difference_compare","bool",("a","b","c"),"true, если a плюс b больше b минус c","whether a plus b is greater than b minus c","a+b>b-c",lambda a,b,c:a+b>b-c,p),
 ("v9_mul_difference_pairs","int",("a","b","c","d"),"произведение разностей a минус b и c минус d","the product of a minus b and c minus d","(a-b)*(c-d)",lambda a,b,c,d:(a-b)*(c-d),t)]
 return [
 ("v9_difference_sum_product","int",("a","b","c","d"),"разность a минус b умножить на сумму c и d","the difference a minus b multiplied by the sum of c and d","(a-b)*(c+d)",lambda a,b,c,d:(a-b)*(c+d),t),
 ("v9_or_mixed_order","bool",("a","b","c"),"true, если a больше b или b меньше c","whether a exceeds b or b is below c","a>b||b<c",lambda a,b,c:a>b or b<c,p),
 ("v9_compare_product_sum","bool",("a","b","c","d"),"true, если произведение a и c меньше суммы b и d","whether the product of a and c is less than the sum of b and d","a*c<b+d",lambda a,b,c,d:a*c<b+d,t),
 ("v9_conditional_sum_difference","int",("a","b","c"),"если a меньше b, верни сумму a и c, иначе разность b минус c","the sum of a and c if a is below b, otherwise the difference b minus c","a<b?a+c:b-c",lambda a,b,c:a+c if a<b else b-c,p)]
def shape(r):
 expr=r["answer"].split("return",1)[1].split(";",1)[0]
 for i,n in enumerate(r["args"]):expr=re.sub(r"\b"+re.escape(n)+r"\b",chr(97+i),expr)
 return re.sub(r"\s+","",expr)
def build_v9():
 old,previous,copies,od,oa,nd,na=build_v8();train=old+previous
 rng=random.Random(912);nums=[i for i in range(2,3900) if i not in HOLD9]
 newdev=[];newaudit=[]
 for lg in LANGS:
  for s in probes(4013,True):newdev.append(named(lg,rename(s,DEV[0]),RN[1],"dev","unseen_family"))
  for s in param(4019)[2:5]:newdev.append(named(lg,rename(s,DEV[1]),EN[1],"dev","unseen_constant"))
  for i,s in enumerate(probes(4093,False)):newaudit.append(named(lg,rename(s,AUD[i%2]),EN[2],"audit","unseen_family"))
  for s in param(4099)[2:5]:newaudit.append(named(lg,rename(s,AUD[1]),RN[2],"audit","unseen_constant"))
 audit=od+oa+nd+na+newdev+newaudit
 forbidden_prompt={r["prompt"] for r in audit};forbidden_answer={r["answer"] for r in audit}
 blocked_families={r["family"] for r in audit if r["kind"]=="unseen_family"}
 newshapes={shape(r) for r in newdev+newaudit if r["kind"]=="unseen_family"}
 assert not newshapes&{shape(r) for r in train if r["lang"] in LANGS}
 all_shapes={shape(r) for r in od+oa+nd+na if r["lang"] in LANGS and r["kind"]=="unseen_family"}
 train_pairs=[];new=[]
 # Both answers for each pair are independently true references. Their conditions
 # share precisely the same signature but require different expression semantics.
 for lg in LANGS:
  for i in range(2600):
   n=rng.choice(nums);sp=specs(n)+train_specs(n)+simple()+param(n)
   group=collections.defaultdict(list)
   for s in sp:
    if s[0] not in blocked_families:group[(s[1],len(s[2]))].append(s)
   group={k:v for k,v in group.items() if len(v)>=2 and k[1]>=2}
   key=rng.choice(list(group));xs=group[key]
   a,b=rng.sample(xs,2)
   if a[0]==b[0]:continue
   if not any(a[6](*v)!=b[6](*v) for v in itertools.product((-3,0,2),repeat=key[1])):continue
   if i%3==0:names=tuple(list("abcd"))
   elif i%3==1:names=rng.choice(NAMESETS)
   else:names=tuple("p"+''.join(rng.choice(string.ascii_lowercase) for _ in range(rng.randint(1,4)))+("_"+str(rng.randrange(1,10)) if rng.random()<.2 else "") for j in range(4))
   if len(set(names))<4 or names in DEV+AUD:continue
   form=rng.choice(RN+EN)
   ra=named(lg,rename(a,names),form,"train","semantic_contrast");rb=named(lg,rename(b,names),form,"train","semantic_contrast")
   if any(r["answer"] in forbidden_answer or r["prompt"] in forbidden_prompt or shape(r) in newshapes for r in (ra,rb)):continue
   if ra["answer"]==rb["answer"]:continue
   new.extend([ra,rb]);train_pairs.append((ra,rb))
 # The old heldout set was never used to generate the new pairs.
 assert len(train_pairs)>3000
 assert not {r["prompt"] for r in train+new+copies}&forbidden_prompt
 assert not {r["answer"] for r in train+new+copies}&forbidden_answer
 assert not {r["family"] for r in train+new}&blocked_families
 return train,new,copies,train_pairs,od+nd,oa+na,newdev,newaudit
