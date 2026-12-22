"""Original counterfactual constants and compositional C#/C++ tasks for Lexia V2.
Prior heldout task prompts/answers/families remain excluded from training.
"""
import re,random,copy
from .lexia_native import build_native,param,rec,RUT,ENT,LANGS
from .lexia_data import build as build_py
HELD_NUM={31,37,43,59,53,67,109,113}
# Distinct composition from old audit/dev families, with limited scalar arithmetic.
def comp(n):
    cases=[[-5,2],[0,0],[12,-8],[9,11],[n-1,n+1],[n,n]]
    return [
     ("scaled_sum","int",("a","b"),f"сумму a и b, умноженную на {n}",f"the sum of a and b multiplied by {n}",f"(a+b)*{n}",lambda a,b:(a+b)*n,cases),
     ("scaled_difference","int",("a","b"),f"разность a минус b, умноженную на {n}",f"the difference a minus b multiplied by {n}",f"(a-b)*{n}",lambda a,b:(a-b)*n,cases),
     ("offset_product","int",("a","b"),f"произведение a и b плюс {n}",f"the product of a and b plus {n}",f"a*b+{n}",lambda a,b:a*b+n,cases),
     ("product_offset","int",("a","b"),f"a умножить на сумму b и {n}",f"a multiplied by the sum of b and {n}",f"a*(b+{n})",lambda a,b:a*(b+n),cases),
     ("sum_threshold","bool",("a","b"),f"true, если сумма a и b не меньше {n}",f"whether the sum of a and b is at least {n}",f"a+b>={n}",lambda a,b:a+b>=n,[[n-1,0],[n,0],[n+1,0],[-n,n],[2,n-2]]),
     ("difference_threshold","bool",("a","b"),f"true, если a минус b меньше {n}",f"whether a minus b is less than {n}",f"a-b<{n}",lambda a,b:a-b<n,[[n-1,0],[n,0],[n+1,0],[-n,n],[2,n-2]]),
     ("both_greater","bool",("a","b"),f"true, если каждое из a и b строго больше {n}",f"whether both a and b exceed {n}",f"a>{n}&&b>{n}",lambda a,b:a>n and b>n,[[n-1,n+1],[n,n+1],[n+1,n+1],[n+1,n-1],[-1,-1]]),
     ("either_less","bool",("a","b"),f"true, если хотя бы одно из a и b меньше {n}",f"whether either a or b is less than {n}",f"a<{n}||b<{n}",lambda a,b:a<n or b<n,[[n-1,n+1],[n,n+1],[n+1,n+1],[n+1,n-1],[-1,-1]]),
     ("lower_cap","int",("x",),f"x, если x не меньше {n}, иначе {n}",f"x floored at {n}",f"x<{n}?{n}:x",lambda x:max(x,n),[[n-1],[n],[n+1],[-n],[2*n]]),
     ("scaled_square","int",("x",),f"квадрат x, умноженный на {n}",f"the square of x multiplied by {n}",f"x*x*{n}",lambda x:x*x*n,[[-3],[0],[7],[-11],[n]]),
     ("offset_square","int",("x",),f"квадрат суммы x и {n}",f"the square of the sum of x and {n}",f"(x+{n})*(x+{n})",lambda x:(x+n)**2,[[-n],[0],[7],[-11],[n]]),
    ]
def fresh_family(n,dev):
    if dev:return [
      ("sum_modulo","bool",("a","b"),f"true, если сумма a и b делится на {n}",f"whether the sum of a and b is divisible by {n}",f"(a+b)%{n}==0",lambda a,b:(a+b)%n==0,[[n-1,1],[n,1],[0,0],[-n,0],[1,1]]),
      ("shift_compare","bool",("a","b"),f"true, если a больше b плюс {n}",f"whether a exceeds b plus {n}",f"a>b+{n}",lambda a,b:a>b+n,[[n,0],[n+1,0],[n+1,1],[-1,-n-2],[0,0]]),
    ]
    return [
      ("sum_square","int",("a","b"),"квадрат суммы a и b","the square of the sum of a and b","(a+b)*(a+b)",lambda a,b:(a+b)**2,[[-5,2],[0,0],[12,-8],[9,11],[-3,3]]),
      ("sum_offset","int",("a","b"),f"сумму a и b минус {n}",f"the sum of a and b minus {n}",f"a+b-{n}",lambda a,b:a+b-n,[[-5,2],[0,0],[12,-8],[9,11],[n,0]]),
      ("scaled_abs","int",("x",),f"модуль x, умноженный на {n}",f"the absolute value of x multiplied by {n}",f"(x<0?-x:x)*{n}",lambda x:abs(x)*n,[[-5],[0],[8],[-n],[n]]),
      ("both_below","bool",("a","b"),f"true, если оба значения a и b меньше {n}",f"whether both a and b are less than {n}",f"a<{n}&&b<{n}",lambda a,b:a<n and b<n,[[n-1,n-1],[n,n-1],[n+1,n-1],[n-1,n+1],[-5,0]]),
    ]
def add_tests(r):
    r=copy.deepcopy(r);fam=r["family"];a=r["answer"];ints=[int(x) for x in re.findall(r"(?<![A-Za-z0-9])\d+(?![A-Za-z0-9])",a)]
    if not ints:return r
    n=ints[0]
    def push(args,expected):
        if not any(t["args"]==args for t in r["tests"]):r["tests"].append(dict(args=args,expected=expected))
    if fam in ("string_prefix","string_suffix"):
        # Nonrepetitive long strings make 59 vs 500 distinguishable.
        for size in (max(0,n-1),n,n+1,2*n+7,601):
            s="".join(chr(33+i%90) for i in range(size));push([s],s[:n] if fam=="string_prefix" else s[-n:])
    elif fam in ("divisible_k","multiple_of"):
        for x in (2*n,2*n-1,2*n+1,-2*n,-2*n+1):push([x],x%n==0)
    elif fam in ("greater_k","greater_than","less_k","clamp_upper_k"):
        for x in (-n,0,n-1,n,n+1,2*n):
            v=x>n if fam in ("greater_k","greater_than") else x<n if fam=="less_k" else min(x,n)
            push([x],v)
    return r
def build_v2():
    old,od,oa=build_native();py,pd,pa=build_py()
    for r in py+pd+pa:r["lang"]="python"
    olddev=[add_tests(r) for r in od+pd[:4]];oldaudit=[add_tests(r) for r in oa+pa]
    # Randomized wide constants, expressly not prior or new heldout values.
    nums=[n for n in range(2,121) if n not in HELD_NUM]
    pairs=[];new=[];rng=random.Random(822)
    for lang in LANGS:
        for i in range(1100):
            a=rng.choice(nums);near=[n for n in nums if 0<abs(n-a)<=2];b=rng.choice(near) if near and i%3 else rng.choice([n for n in nums if n!=a]);family=rng.randrange(18)
            sa=(param(a)+comp(a))[family];sb=(param(b)+comp(b))[family]
            p=rng.choice(RUT[:4]+ENT[:3])
            ra=rec(lang,sa,p,"train","new_counterfactual");rb=rec(lang,sb,p,"train","new_counterfactual")
            pairs.append((ra,rb));new.extend([ra,rb])
        for i in range(300):
            n=rng.choice(nums);a,b=rng.choice([(0,1),(3,4),(7,8),(9,10),(13,14)])
            specs=param(n)+comp(n);p=rng.choice(RUT[:4]+ENT[:3])
            ra=rec(lang,specs[a],p,"train","new_operation_pair");rb=rec(lang,specs[b],p,"train","new_operation_pair")
            pairs.append((ra,rb));new.extend([ra,rb])
    # Deduplicate training prompt-answer rows; prior data replay remains separate.
    seen=set();new=[r for r in new if (r["prompt"],r["answer"]) not in seen and not seen.add((r["prompt"],r["answer"]))]
    newdev=[];newaudit=[]
    for lang in LANGS:
        for s in param(53)[:4]+fresh_family(109,True):newdev.append(add_tests(rec(lang,s,RUT[4],"dev","unseen_family" if s[0] in {"sum_modulo","shift_compare"} else "unseen_constant")))
        for s in param(67)[3:]+fresh_family(113,False):newaudit.append(add_tests(rec(lang,s,ENT[3],"audit","unseen_family" if s[0] in {"sum_square","sum_offset","scaled_abs","both_below"} else "unseen_constant")))
    forbidden_prompt={r["prompt"] for r in olddev+oldaudit+newdev+newaudit};forbidden_answer={r["answer"] for r in olddev+oldaudit+newdev+newaudit}
    assert not {r["prompt"] for r in old+py+new}&forbidden_prompt
    assert not {r["answer"] for r in old+py+new}&forbidden_answer
    assert not {r["family"] for r in old+py+new}&{r["family"] for r in olddev+oldaudit+newdev+newaudit if r["kind"]=="unseen_family"}
    return old+py,new,pairs,olddev,oldaudit,newdev,newaudit
