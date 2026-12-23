"""Whole-span identifier/signature copy curriculum; independent native code audit."""
import random,string
from .lexia_native import rec,RUT,ENT,LANGS,param,signature
from .lexia_v3_data import train_specs
from .lexia_v4_data import specs
from .lexia_v6_data import rename,named,RN,EN
from .lexia_v7_data import build_v7,HOLD7,DEV_NAMES,AUDIT_NAMES
HOLD8=HOLD7|{2603,2707,3109,3301,3331,3593,4001,4003}
DN=[("ravelin","mornix","talven","keldor"),("west_7","east_3","index_5","axis_2")]
AN=[("voskar","delnix","serval","tarvex"),("flux_7","rate_3","mark_5","peak_2")]
def novel(n,dev):
    t=[[1,2,3,4],[-5,2,9,-3],[0,0,0,0],[4,2,7,5],[n,1,-n,2],[9,9,9,9],[7,-3,4,-2]]
    p=[[1,2,3],[-5,2,9],[0,0,0],[4,2,7],[n,1,-n],[9,9,9],[7,-3,4]]
    if dev:return [
      ("a_plus_c_times_b","int",("a","b","c"),"a плюс произведение c и b","a plus the product of c and b","a+c*b",lambda a,b,c:a+c*b,p),
      ("sum_compare_products_swap","bool",("a","b","c","d"),"true, если сумма a и c больше произведения b и d","whether a plus c exceeds b times d","a+c>b*d",lambda a,b,c,d:a+c>b*d,t),
    ]
    return [
      ("c_times_sum_ab","int",("a","b","c"),"c умножить на сумму a и b","c multiplied by the sum of a and b","c*(a+b)",lambda a,b,c:c*(a+b),p),
      ("product_compare_cross","bool",("a","b","c","d"),"true, если произведение a и d меньше произведения b и c","whether a times d is less than b times c","a*d<b*c",lambda a,b,c,d:a*d<b*c,t),
      ("conditional_neq_c","int",("a","b","c"),f"если a отличается от b, верни c плюс {n}, иначе c минус {n}",f"c plus {n} if a differs from b, otherwise c minus {n}",f"a!=b?c+{n}:c-{n}",lambda a,b,c:c+n if a!=b else c-n,p),
      ("weighted_diff_cross","int",("a","b","c","d"),f"разность a минус c умножить на {n}, затем прибавить сумму b и d",f"a minus c multiplied by {n}, then add b plus d",f"(a-c)*{n}+b+d",lambda a,b,c,d:(a-c)*n+b+d,t),
    ]
def build_v8():
    old,previous,copies,od,oa,nd,na=build_v7();train=old+previous
    rng=random.Random(888);nums=[i for i in range(2,4000) if i not in HOLD8]
    reserved={n for group in DEV_NAMES+AUDIT_NAMES+DN+AN for n in group}
    used=set(reserved)
    def name():
        while True:
            n="q"+"".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randint(2,7)))
            if rng.random()<.25:n+="_"+str(rng.randint(1,9))
            if n not in used:used.add(n);return n
    new=[];copy=[]
    for lg in LANGS:
        for i in range(1800):
            n=rng.choice(nums);sp=rng.choice(specs(n)+train_specs(n)+param(n))
            r=named(lg,rename(sp,tuple(name() for _ in range(4))),rng.choice(RN+EN),"train","span_aligned");new.append(r)
            sig=signature(lg,r["ret"],r["args"])
            copy.append(dict(lang=lg,prompt=f"Copy the exact function signature, without explanation: {sig}",answer=sig,args=r["args"],kind="signature_copy"))
            for nm in r["args"]:copy.append(dict(lang=lg,prompt=f"Copy the complete identifier precisely: {nm}",answer=nm,args=[nm],kind="identifier_copy"))
            if i%2==0:copy.append(dict(lang=lg,prompt=f"Copy the complete integer: {n}",answer=str(n),args=[],kind="integer_copy"))
    newdev=[];newaudit=[]
    for lg in LANGS:
        for s in novel(2603,True):newdev.append(named(lg,rename(s,DN[0]),RN[0],"dev","unseen_family"))
        for s in param(2707)[:3]:newdev.append(named(lg,rename(s,DN[1]),EN[0],"dev","unseen_constant"))
        for s in novel(3109,False):newaudit.append(named(lg,rename(s,AN[0]),EN[0],"audit","unseen_family"))
        for s in param(3301)[2:5]:newaudit.append(named(lg,rename(s,AN[1]),RN[0],"audit","unseen_constant"))
    audit=od+oa+nd+na+newdev+newaudit
    forbidden_prompt={r["prompt"] for r in audit};forbidden_answer={r["answer"] for r in audit}
    assert not {r["prompt"] for r in train+new+copy}&forbidden_prompt
    assert not {r["answer"] for r in train+new+copy}&forbidden_answer
    assert not {r["family"] for r in train+new}&{r["family"] for r in audit if r["kind"]=="unseen_family"}
    return train,new,copy,od+nd,oa+na,newdev,newaudit
