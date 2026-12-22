"""Original structured semantic plans and code tasks; final evaluation remains raw code."""
import re,random
from .lexia_native import rec,RUT,ENT,LANGS,param,parse_expression,signature
from .lexia_v3_data import build_v3,record,R3,E3
from .lexia_v2_data import HELD_NUM
HOLD=HELD_NUM|{127,129,131,137,139,211,223,227,233}
def specs(n):
 t=[[1,2,3,4],[-5,2,9,-3],[0,0,0,0],[4,2,7,5],[n,1,-n,2],[9,9,9,9],[7,-3,4,-2]]
 p=[[1,2,3],[-5,2,9],[0,0,0],[4,2,7],[n,1,-n],[9,9,9],[7,-3,4]]
 q=[[-5,2],[0,0],[12,-8],[9,11],[n,n-1],[n-1,n],[n,n],[-n,n]]
 return [
 ("sum_products_four","int",("a","b","c","d"),"сумму произведений a на b и c на d","the sum of the products a times b and c times d","a*b+c*d",lambda a,b,c,d:a*b+c*d,t),
 ("sum_diff_four","int",("a","b","c","d"),"сумму a и b минус c минус d","the sum of a and b minus c minus d","a+b-c-d",lambda a,b,c,d:a+b-c-d,t),
 ("compare_sums_four","bool",("a","b","c","d"),"true, если сумма a и b больше суммы c и d","whether the sum of a and b exceeds the sum of c and d","a+b>c+d",lambda a,b,c,d:a+b>c+d,t),
 ("conditional_four","int",("a","b","c","d"),"если a больше b, верни сумму c и d, иначе разность c минус d","the sum of c and d if a exceeds b, otherwise c minus d","a>b?c+d:c-d",lambda a,b,c,d:c+d if a>b else c-d,t),
 ("product_sums_four","int",("a","b","c","d"),"произведение суммы a и b и суммы c и d","the product of the sums a plus b and c plus d","(a+b)*(c+d)",lambda a,b,c,d:(a+b)*(c+d),t),
 ("both_pairs_order","bool",("a","b","c","d"),"true, если a больше b и c меньше d","whether a exceeds b and c is less than d","a>b&&c<d",lambda a,b,c,d:a>b and c<d,t),
 ("either_pairs_order","bool",("a","b","c","d"),"true, если a больше b или c меньше d","whether a exceeds b or c is less than d","a>b||c<d",lambda a,b,c,d:a>b or c<d,t),
 ("sum_three_threshold","bool",("a","b","c"),f"true, если сумма a, b и c больше {n}",f"whether the sum of a, b and c exceeds {n}",f"a+b+c>{n}",lambda a,b,c:a+b+c>n,p+[[n,0,0],[n,1,0]]),
 ("product_sum_three_plus","int",("a","b","c"),f"произведение a и b, затем прибавить c и {n}",f"the product a times b, then add c and {n}",f"a*b+c+{n}",lambda a,b,c:a*b+c+n,p),
 ("difference_times_three_plus","int",("a","b","c"),f"разность a минус b умножить на c, затем прибавить {n}",f"the difference a minus b multiplied by c, then add {n}",f"(a-b)*c+{n}",lambda a,b,c:(a-b)*c+n,p),
 ("sum_two_threshold","bool",("a","b"),f"true, если сумма a и b меньше {n}",f"whether the sum of a and b is less than {n}",f"a+b<{n}",lambda a,b:a+b<n,q+[[n,0],[n-1,0],[n+1,0]]),
 ("a_double_plus_n","int",("a",),f"удвоить a и прибавить {n}",f"double a then add {n}",f"a*2+{n}",lambda a:a*2+n,[[0],[1],[-5],[n],[-n]]),
 ("weighted_pair","int",("a","b"),f"a умножить на {n}, прибавить удвоенное b",f"a multiplied by {n} plus twice b",f"a*{n}+2*b",lambda a,b:a*n+2*b,q),
 ("threshold_or_equal","bool",("a","b"),f"true, если a больше {n} или b равно {n}",f"whether a exceeds {n} or b equals {n}",f"a>{n}||b=={n}",lambda a,b:a>n or b==n,q+[[n+1,n-1],[n-1,n],[n-1,n-1]]),
 ]
def novel(n,dev):
 t=[[1,2,3,4],[-5,2,9,-3],[0,0,0,0],[4,2,7,5],[n,1,-n,2],[9,9,9,9],[7,-3,4,-2]]
 p=[[1,2,3],[-5,2,9],[0,0,0],[4,2,7],[n,1,-n],[9,9,9],[7,-3,4]]
 if dev:return [
 ("diff_products_four","int",("a","b","c","d"),"разность произведения a на b и произведения c на d","the product a times b minus product c times d","a*b-c*d",lambda a,b,c,d:a*b-c*d,t),
 ("sum_three_below","bool",("a","b","c"),f"true, если сумма a, b и c меньше {n}",f"whether the sum of a, b and c is less than {n}",f"a+b+c<{n}",lambda a,b,c:a+b+c<n,p+[[n,0,0],[n,1,0]]),
 ("conditional_four_reverse","int",("a","b","c","d"),"если a меньше b, верни произведение c и d, иначе сумму c и d","the product c times d if a is less than b, otherwise c plus d","a<b?c*d:c+d",lambda a,b,c,d:c*d if a<b else c+d,t),
 ]
 return [
 ("a_times_sum_bc","int",("a","b","c"),"a умножить на сумму b и c","a multiplied by the sum of b and c","a*(b+c)",lambda a,b,c:a*(b+c),p),
 ("compare_differences_four","bool",("a","b","c","d"),"true, если a минус b меньше c минус d","whether a minus b is less than c minus d","a-b<c-d",lambda a,b,c,d:a-b<c-d,t),
 ("sum_products_plus_n","int",("a","b","c","d"),f"сумму произведений a на b и c на d, плюс {n}",f"the sum of products a times b and c times d plus {n}",f"a*b+c*d+{n}",lambda a,b,c,d:a*b+c*d+n,t),
 ("conditional_three_product","int",("a","b","c"),"если a больше b, верни произведение b и c, иначе сумму a и c","b times c if a exceeds b, otherwise a plus c","a>b?b*c:a+c",lambda a,b,c:b*c if a>b else a+c,p),
 ("both_pairs_less","bool",("a","b","c","d"),"true, если a меньше b и c меньше d","whether a is less than b and c is less than d","a<b&&c<d",lambda a,b,c,d:a<b and c<d,t),
 ("weighted_sum_three","int",("a","b","c"),f"сумму a и b умножить на {n}, затем вычесть c",f"the sum of a and b multiplied by {n}, then subtract c",f"(a+b)*{n}-c",lambda a,b,c:(a+b)*n-c,p),
 ]
def plan_from_expr(expr,params,ret):
    tree=parse_expression(expr,params,ret)
    names={"+":"ADD","-":"SUB","*":"MUL","/":"DIV","%":"MOD","<":"LT",">":"GT","<=":"LE",">=":"GE","==":"EQ","!=":"NE","&&":"AND","||":"OR","!":"NOT","?:":"IF"}
    def walk(t):
        typ,op,*a=t
        if op=="literal":return str(a[0]).lower()
        if op=="name":return a[0]
        if len(a)==1:return ("NEG" if op=="-" else "POS" if op=="+" else "NOT")+"("+walk(a[0])+")"
        return names[op]+"("+",".join(walk(x) for x in a)+")"
    return walk(tree)
def aux(r):
    expr=re.search(r"return\s+([^;{}]+);",r["answer"]).group(1).strip()
    plan=plan_from_expr(expr,r["args"],r["ret"]);lg="C#" if r["lang"]=="csharp" else "C++"
    sig=signature(r["lang"],r["ret"],r["args"])
    return [
    dict(lang=r["lang"],kind="plan",prompt=r["prompt"]+" Вместо кода верни только дерево операций ADD/SUB/MUL/IF/GT/LT.",answer=plan),
    dict(lang=r["lang"],kind="serialize",prompt=f"Write the complete {lg} function {sig} for this operation tree: {plan}. Code only.",answer=r["answer"]),
    dict(lang=r["lang"],kind="expression",prompt=f"{r['prompt']} Instead of the full function, give only the return expression.",answer=expr),
    ]
def build_v4():
 old,previous,contrast,od,oa,nd,na=build_v3()
 train=old+previous
 nums=[n for n in range(2,251) if n not in HOLD]
 rng=random.Random(844);new=[]
 for lg in LANGS:
  for i in range(1800):
   n=rng.choice(nums);s=rng.choice(specs(n)+param(n));p=rng.choice(R3+E3)
   new.append(record(lg,s,p,"train","structured_composition"))
 # Code-only and plan tasks generated exclusively from original train records.
 seen=set();new=[r for r in new if (r["prompt"],r["answer"]) not in seen and not seen.add((r["prompt"],r["answer"]))]
 native=[r for r in train if r["lang"] in LANGS]
 selected=rng.sample(native,min(2500,len(native)))+new
 auxiliaries=[]
 for r in selected:
  try:auxiliaries.extend(aux(r))
  except ValueError:pass
 for n in nums:
  auxiliaries.extend([dict(lang=lg,kind="copy",prompt=f"Верни только указанное число: {n}.",answer=str(n)) for lg in LANGS])
 newdev=[];newaudit=[]
 for lg in LANGS:
  for s in novel(211,True):newdev.append(record(lg,s,R3[1],"dev","unseen_family"))
  for s in param(223)[:2]:newdev.append(rec(lg,s,ENT[3],"dev","unseen_constant"))
  for s in novel(227,False):newaudit.append(record(lg,s,E3[1],"audit","unseen_family"))
  for s in param(233)[2:4]:newaudit.append(rec(lg,s,RUT[4],"audit","unseen_constant"))
 audit=od+oa+nd+na+newdev+newaudit
 forbidden_prompt={r["prompt"] for r in audit};forbidden_answer={r["answer"] for r in audit}
 assert not {r["prompt"] for r in train+new+auxiliaries}&forbidden_prompt
 assert not {r["answer"] for r in train+new+auxiliaries}&forbidden_answer
 assert not {r["family"] for r in train+new}&{r["family"] for r in audit if r["kind"]=="unseen_family"}
 return train,new,auxiliaries,od+nd,oa+na,newdev,newaudit
