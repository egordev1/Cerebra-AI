"""Original compositional scalar C#/C++ examples; all preceding and fresh audits excluded."""
import random
from .lexia_native import rec,RUT,ENT,LANGS,param
from .lexia_v2_data import build_v2,add_tests,HELD_NUM
R3=["Сделай функцию {sig} на {lang}. Вычисли по шагам и верни {desc}. Только полный код.",
    "В коде {lang} нужна функция {sig}, возвращающая {desc}. Соблюдай сигнатуру."]
E3=["Write the complete {lang} function {sig}. Compute and return {desc}; preserve the signature.",
    "In {lang}, implement {sig} to return {desc}. Use one return statement."]
# rec() distinguishes RU vs EN via membership in original RUT; custom prompts below
# explicitly choose language, then replace only prompt text.
def record(lg,spec,p,split,kind):
    r=rec(lg,spec,RUT[0],split,kind)
    from .lexia_native import signature
    family,ret,args,ru,en,*_=spec
    r["prompt"]=p.format(lang="C#" if lg=="csharp" else "C++",sig=signature(lg,ret,args),desc=ru if p in R3 else en)
    return r
def train_specs(n):
    t=[[1,2,3],[9,2,3],[1,8,2],[-5,-2,-3],[0,0,0],[3,3,3],[7,-3,4],[-5,2,9]]
    p=[[-5,2],[0,0],[12,-8],[9,11],[n,n-1],[n-1,n],[n,n],[-n,n]]
    return [
    ("add_multiply_three","int",("a","b","c"),"сумму a и b, умноженную на c","the sum of a and b multiplied by c","(a+b)*c",lambda a,b,c:(a+b)*c,t),
    ("multiply_add_three","int",("a","b","c"),"произведение a и b плюс c","the product of a and b plus c","a*b+c",lambda a,b,c:a*b+c,t),
    ("subtract_add_three","int",("a","b","c"),"разность a минус b плюс c","a minus b plus c","a-b+c",lambda a,b,c:a-b+c,t),
    ("sum_over_c","bool",("a","b","c"),"true, если сумма a и b больше c","whether the sum of a and b exceeds c","a+b>c",lambda a,b,c:a+b>c,t),
    ("product_over_c","bool",("a","b","c"),"true, если произведение a и b больше c","whether a times b exceeds c","a*b>c",lambda a,b,c:a*b>c,t),
    ("sum_c_below_b","bool",("a","b","c"),"true, если сумма a и c меньше b","whether the sum of a and c is less than b","a+c<b",lambda a,b,c:a+c<b,t),
    ("descending_three","bool",("a","b","c"),"true, если a больше b, а b больше c","whether a is greater than b and b is greater than c","a>b&&b>c",lambda a,b,c:a>b and b>c,t),
    ("ascending_three","bool",("a","b","c"),"true, если a меньше b, а b меньше c","whether a is less than b and b is less than c","a<b&&b<c",lambda a,b,c:a<b and b<c,t),
    ("either_even","bool",("a","b"),"true, если хотя бы одно из a и b чётное","whether either a or b is even","a%2==0||b%2==0",lambda a,b:a%2==0 or b%2==0,p),
    ("either_zero","bool",("a","b"),"true, если хотя бы одно из a и b равно нулю","whether either a or b is zero","a==0||b==0",lambda a,b:a==0 or b==0,p+[[0,5],[5,0]]),
    ("both_nonzero","bool",("a","b"),"true, если ни a, ни b не равно нулю","whether neither a nor b is zero","a!=0&&b!=0",lambda a,b:a!=0 and b!=0,p+[[0,5],[5,0]]),
    ("a_scaled_minus_b","int",("a","b"),f"a умножить на {n}, затем вычесть b",f"a multiplied by {n}, then subtract b",f"a*{n}-b",lambda a,b:a*n-b,p),
    ("b_scaled_plus_a","int",("a","b"),f"b умножить на {n}, затем прибавить a",f"b multiplied by {n}, then add a",f"b*{n}+a",lambda a,b:b*n+a,p),
    ("ternary_ab","int",("a","b"),"если a больше b, верни a минус b, иначе a плюс b","a minus b if a is greater than b, otherwise a plus b","a>b?a-b:a+b",lambda a,b:a-b if a>b else a+b,p),
    ("ternary_ba","int",("a","b"),"если a меньше b, верни b минус a, иначе a умножить на b","b minus a if a is less than b, otherwise a times b","a<b?b-a:a*b",lambda a,b:b-a if a<b else a*b,p),
    ("offset_and_square","int",("a","b"),f"квадрат a плюс b, затем прибавить {n}",f"the square of a plus b and then add {n}",f"a*a+b+{n}",lambda a,b:a*a+b+n,p),
    ("square_b_minus_a","int",("a","b"),"квадрат b минус a","the square of b minus a","b*b-a",lambda a,b:b*b-a,p),
    ("a_times_b_minus_n","int",("a","b"),f"a умножить на b минус {n}, сначала вычесть {n} из b",f"a times the difference b minus {n}",f"a*(b-{n})",lambda a,b:a*(b-n),p),
    ("n_minus_a_plus_b","int",("a","b"),f"{n} минус a, затем прибавить b",f"{n} minus a, then add b",f"{n}-a+b",lambda a,b:n-a+b,p),
    ("both_between","bool",("a","b"),f"true, если a меньше {n}, а b больше {n}",f"whether a is below {n} and b is above {n}",f"a<{n}&&b>{n}",lambda a,b:a<n and b>n,p+[[n-1,n+1],[n,n+1],[n+1,n-1]]),
    ]
def novel(n,dev):
    t=[[1,2,3],[9,2,3],[1,8,2],[-5,-2,-3],[0,0,0],[3,3,3],[7,-3,4],[-5,2,9]]
    p=[[-5,2],[0,0],[12,-8],[9,11],[n,n-1],[n-1,n],[n,n],[-n,n]]
    if dev:return [
      ("multiply_subtract_three","int",("a","b","c"),"произведение a и b минус c","the product of a and b minus c","a*b-c",lambda a,b,c:a*b-c,t),
      ("sum_below_c","bool",("a","b","c"),"true, если сумма a и b меньше c","whether the sum of a and b is less than c","a+b<c",lambda a,b,c:a+b<c,t),
      ("conditional_eq","int",("a","b"),f"если a равно b, верни {n}, иначе a минус b",f"{n} if a equals b, otherwise a minus b",f"a==b?{n}:a-b",lambda a,b:n if a==b else a-b,p),
    ]
    return [
      ("a_times_diff_bc","int",("a","b","c"),"a умножить на разность b минус c","a multiplied by the difference b minus c","a*(b-c)",lambda a,b,c:a*(b-c),t),
      ("or_ascending_three","bool",("a","b","c"),"true, если a меньше b или b меньше c","whether a is less than b or b is less than c","a<b||b<c",lambda a,b,c:a<b or b<c,t),
      ("sum_squares_three","int",("a","b","c"),"сумму квадратов a, b и c","the sum of the squares of a, b and c","a*a+b*b+c*c",lambda a,b,c:a*a+b*b+c*c,t),
      ("conditional_equal_product","int",("a","b"),f"если a и b равны, верни их произведение, иначе {n}",f"the product of a and b if they are equal, otherwise {n}",f"a==b?a*b:{n}",lambda a,b:a*b if a==b else n,p),
      ("n_times_diff_ba","int",("a","b"),f"{n} умножить на разность b минус a",f"{n} multiplied by the difference b minus a",f"{n}*(b-a)",lambda a,b:n*(b-a),p),
      ("a_and_b_unequal_n","bool",("a","b"),f"true, если и a, и b не равны {n}",f"whether both a and b differ from {n}",f"a!={n}&&b!={n}",lambda a,b:a!=n and b!=n,p+[[n,n+1],[n+1,n],[n+1,n+1]]),
    ]
def build_v3():
    old,previous,pairs,od,oa,nd,na=build_v2()
    train=old+previous
    rng=random.Random(833);nums=[i for i in range(2,122) if i not in HELD_NUM|{71,73,127,131}]
    additions=[];contrasts=[]
    for lg in LANGS:
        # Original compositional variants with deliberate contrast between operations
        # of equal signature. Train on many numbers; old/fresh audit values excluded.
        for i in range(1000):
            n=rng.choice(nums);sp=train_specs(n);a,b=rng.choice([(0,1),(1,2),(3,4),(3,5),(6,7),(8,9),(9,10),(11,12),(13,14),(15,16),(17,18),(18,15)])
            p=rng.choice(R3+E3)
            ra=record(lg,sp[a],p,"train","composition");rb=record(lg,sp[b],p,"train","composition")
            contrasts.append((ra,rb));additions.extend([ra,rb])
    seen=set();additions=[r for r in additions if (r["prompt"],r["answer"]) not in seen and not seen.add((r["prompt"],r["answer"]))]
    newdev=[];newaudit=[]
    for lg in LANGS:
        for s in novel(127,True):newdev.append(record(lg,s,R3[1],"dev","unseen_family"))
        for s in param(127)[:2]:newdev.append(rec(lg,s,ENT[3],"dev","unseen_constant"))
        for s in novel(131,False):newaudit.append(record(lg,s,E3[1],"audit","unseen_family"))
        for s in param(131)[2:4]:newaudit.append(rec(lg,s,RUT[4],"audit","unseen_constant"))
    audit=od+oa+nd+na+newdev+newaudit
    forbidden_prompt={r["prompt"] for r in audit};forbidden_answer={r["answer"] for r in audit}
    assert not {r["prompt"] for r in train+additions}&forbidden_prompt
    assert not {r["answer"] for r in train+additions}&forbidden_answer
    assert not {r["family"] for r in train+additions}&{r["family"] for r in audit if r["kind"]=="unseen_family"}
    return train,additions,contrasts,od+nd,oa+na,newdev,newaudit
