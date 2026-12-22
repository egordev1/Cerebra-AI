"""Original model-owned two-turn plan→code curriculum; no external inference solver."""
import re,random
from .lexia_native import rec,RUT,ENT,LANGS,param,signature
from .lexia_v4_data import build_v4,specs,record,plan_from_expr,HOLD
from .lexia_v3_data import R3,E3
HOLD5=HOLD|{503,509,521,523,257,263,269,271}
def plan_prompt(r):
    return r["prompt"]+" Instead of code, return only the operation tree: ADD, SUB, MUL, DIV, MOD, LT, GT, LE, GE, EQ, NE, AND, OR, IF."
def code_prompt(r):
    sig=signature(r["lang"],r["ret"],r["args"])
    return f"Now write the complete function {sig} using your previous operation tree. Output code only."
def dialogue(r):
    expr=re.search(r"return\s+([^;{}]+);",r["answer"]).group(1).strip()
    plan=plan_from_expr(expr,r["args"],r["ret"])
    return [(plan_prompt(r),plan),(code_prompt(r),r["answer"])]
def novel(n,dev):
    t=[[1,2,3,4],[-5,2,9,-3],[0,0,0,0],[4,2,7,5],[n,1,-n,2],[9,9,9,9],[7,-3,4,-2]]
    p=[[1,2,3],[-5,2,9],[0,0,0],[4,2,7],[n,1,-n],[9,9,9],[7,-3,4]]
    q=[[-5,2],[0,0],[n,n],[n,1],[n+1,n-1],[-n,n],[-n,-n],[1,1]]
    if dev:return [
      ("a_plus_b_times_c","int",("a","b","c"),"a плюс произведение b и c","a plus the product of b and c","a+b*c",lambda a,b,c:a+b*c,p),
      ("sum_ge_product","bool",("a","b","c","d"),"true, если сумма a и b не меньше произведения c и d","whether a plus b is at least c times d","a+b>=c*d",lambda a,b,c,d:a+b>=c*d,t),
      ("both_eq_n","bool",("a","b"),f"true, если a и b равны {n}",f"whether both a and b equal {n}",f"a=={n}&&b=={n}",lambda a,b:a==n and b==n,q),
    ]
    return [
      ("a_times_sum_bc_minus_d","int",("a","b","c","d"),"a умножить на сумму b и c, затем вычесть d","a multiplied by the sum of b and c, then subtract d","a*(b+c)-d",lambda a,b,c,d:a*(b+c)-d,t),
      ("product_compare_sum","bool",("a","b","c","d"),"true, если произведение a и b меньше или равно сумме c и d","whether a times b is at most c plus d","a*b<=c+d",lambda a,b,c,d:a*b<=c+d,t),
      ("conditional_eq_four","int",("a","b","c","d"),"если a равно b, верни c минус d, иначе c плюс d","c minus d if a equals b, otherwise c plus d","a==b?c-d:c+d",lambda a,b,c,d:c-d if a==b else c+d,t),
      ("product_sum_mod","bool",("a","b","c","d"),f"true, если сумма произведений a на b и c на d делится на {n}",f"whether the sum of products a times b and c times d is divisible by {n}",f"(a*b+c*d)%{n}==0",lambda a,b,c,d:(a*b+c*d)%n==0,t+[[n,1,0,0],[n,1,1,1]]),
      ("both_divisible","bool",("a","b"),f"true, если оба числа a и b делятся на {n} без остатка",f"whether both a and b are divisible by {n}",f"a%{n}==0&&b%{n}==0",lambda a,b:a%n==0 and b%n==0,q),
      ("conditional_sum_n","int",("a","b","c"),f"если a меньше {n}, верни b плюс c, иначе b минус c",f"b plus c if a is less than {n}, otherwise b minus c",f"a<{n}?b+c:b-c",lambda a,b,c:b+c if a<n else b-c,p+[[n,1,2],[n+1,1,2],[n-1,1,2]]),
    ]
def build_v5():
    old,previous,aux,od,oa,nd,na=build_v4()
    train=old+previous
    rng=random.Random(855);nums=[i for i in range(2,501) if i not in HOLD5]
    new=[]
    for lg in LANGS:
        for i in range(1600):
            n=rng.choice(nums);s=rng.choice(specs(n)+param(n));p=rng.choice(R3+E3)
            new.append(record(lg,s,p,"train","new_plan_code"))
    seen=set();new=[r for r in new if (r["prompt"],r["answer"]) not in seen and not seen.add((r["prompt"],r["answer"]))]
    native=[r for r in train if r["lang"] in LANGS]
    # Two-turn examples drawn only from actual training rows. Native plan is
    # a training target, never supplied as a reference during inference.
    dialogues=[]
    for r in rng.sample(native,min(3500,len(native)))+new:
        try:dialogues.append(dict(lang=r["lang"],family=r["family"],turns=dialogue(r)))
        except ValueError:pass
    newdev=[];newaudit=[]
    for lg in LANGS:
        for s in novel(503,True):newdev.append(record(lg,s,R3[1],"dev","unseen_family"))
        for s in param(509)[:2]:newdev.append(rec(lg,s,ENT[3],"dev","unseen_constant"))
        for s in novel(521,False):newaudit.append(record(lg,s,E3[1],"audit","unseen_family"))
        for s in param(523)[2:4]:newaudit.append(rec(lg,s,RUT[4],"audit","unseen_constant"))
    audit=od+oa+nd+na+newdev+newaudit
    forbidden_prompt={r["prompt"] for r in audit};forbidden_answer={r["answer"] for r in audit}
    assert not {r["prompt"] for r in train+new}&forbidden_prompt
    assert not {r["answer"] for r in train+new}&forbidden_answer
    assert not {d["turns"][-1][1] for d in dialogues}&forbidden_answer
    assert not {r["family"] for r in train+new}&{r["family"] for r in audit if r["kind"]=="unseen_family"}
    return train,new,dialogues,od+nd,oa+na,newdev,newaudit
