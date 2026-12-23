"""Own random identifier and number-copy tasks for learned pointer; disjoint test strings."""
import random,re,string
from .lexia_native import rec,RUT,ENT,LANGS,param
from .lexia_v3_data import train_specs
from .lexia_v4_data import specs
from .lexia_v6_data import build_v6,rename,named,RN,EN,HOLD6
HOLD7=HOLD6|{1307,1919,1441,1729,2401,2203,1009,1013}
DEV_NAMES=[("zarnok","veltir","marvex","sildan"),("riven","torvik","zelmar","faron")]
AUDIT_NAMES=[("norex","velmar","daxin","tervok"),("orvian","seldor","kaiven","branis")]
def novel(n,dev):
    t=[[1,2,3,4],[-5,2,9,-3],[0,0,0,0],[4,2,7,5],[n,1,-n,2],[9,9,9,9],[7,-3,4,-2]]
    p=[[1,2,3],[-5,2,9],[0,0,0],[4,2,7],[n,1,-n],[9,9,9],[7,-3,4]]
    if dev:return [
      ("a_times_c_plus_b","int",("a","b","c"),"произведение a и c плюс b","the product of a and c plus b","a*c+b",lambda a,b,c:a*c+b,p),
      ("compare_sum_difference_four","bool",("a","b","c","d"),"true, если сумма a и b больше разности c минус d","whether a plus b exceeds c minus d","a+b>c-d",lambda a,b,c,d:a+b>c-d,t),
    ]
    return [
      ("b_times_sum_ac","int",("a","b","c"),"b умножить на сумму a и c","b multiplied by the sum of a and c","b*(a+c)",lambda a,b,c:b*(a+c),p),
      ("compare_sum_products_swap","bool",("a","b","c","d"),"true, если произведение a и c меньше суммы b и d","whether a times c is less than b plus d","a*c<b+d",lambda a,b,c,d:a*c<b+d,t),
      ("conditional_eq_c_plus_b","int",("a","b","c"),f"если a равно b, верни c плюс b, иначе {n}",f"c plus b if a equals b, otherwise {n}",f"a==b?c+b:{n}",lambda a,b,c:c+b if a==b else n,p),
      ("weighted_sum_difference_four","int",("a","b","c","d"),f"разность a минус b умножить на {n}, затем прибавить сумму c и d",f"a minus b multiplied by {n}, then add c plus d",f"(a-b)*{n}+c+d",lambda a,b,c,d:(a-b)*n+c+d,t),
    ]
def build_v7():
    old,previous,copies,od,oa,nd,na=build_v6()
    train=old+previous
    rng=random.Random(877);nums=[i for i in range(2,2501) if i not in HOLD7]
    forbidden_names={n for names in DEV_NAMES+AUDIT_NAMES for n in names}
    forbidden_names.update("abstract as base bool break byte case catch char checked class const continue decimal default delegate do double else enum event explicit extern false finally fixed float for foreach goto if implicit in int interface internal is lock long namespace new null object operator out override params private protected public readonly ref return sbyte sealed short sizeof stackalloc static string struct switch this throw true try typeof uint ulong unchecked unsafe ushort using virtual void volatile while alignas alignof and and_eq asm auto bitand bitor compl concept consteval constexpr constinit const_cast co_await co_return co_yield decltype delete dynamic_cast export friend inline mutable noexcept not not_eq nullptr or or_eq register reinterpret_cast requires signed static_assert static_cast template thread_local typedef typeid typename union unsigned wchar_t xor xor_eq".split())
    used=set(forbidden_names)
    def randname():
        while True:
            n="".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randint(4,8)))
            if n not in used and n not in ("this","base","null","true","false","int","bool","class","static","return","var","void","goto","case","char","long","short","float","double","byte","enum","break","continue"):
                used.add(n);return n
    new=[];copy=[]
    for lg in LANGS:
        for i in range(2500):
            n=rng.choice(nums);s=rng.choice(specs(n)+train_specs(n)+param(n))
            names=tuple(randname() for _ in range(4));r=named(lg,rename(s,names),rng.choice(RN+EN),"train","random_named_copy");new.append(r)
            for name in r["args"]:
                copy.append(dict(lang=lg,prompt=f"Copy this exact identifier: {name}.",answer=name,args=[name],kind="copy"))
            if i%2==0:copy.append(dict(lang=lg,prompt=f"Copy integer exactly: {n}.",answer=str(n),args=[],kind="copy"))
    newdev=[];newaudit=[]
    for lg in LANGS:
        for s in novel(1307,True):newdev.append(named(lg,rename(s,DEV_NAMES[0]),RN[0],"dev","unseen_family"))
        for s in param(1919)[:3]:newdev.append(named(lg,rename(s,DEV_NAMES[1]),EN[0],"dev","unseen_constant"))
        for s in novel(2401,False):newaudit.append(named(lg,rename(s,AUDIT_NAMES[0]),EN[0],"audit","unseen_family"))
        for s in param(2203)[2:5]:newaudit.append(named(lg,rename(s,AUDIT_NAMES[1]),RN[0],"audit","unseen_constant"))
    audit=od+oa+nd+na+newdev+newaudit
    forbidden_prompt={r["prompt"] for r in audit};forbidden_answer={r["answer"] for r in audit}
    assert not {r["prompt"] for r in train+new+copy}&forbidden_prompt
    assert not {r["answer"] for r in train+new+copy}&forbidden_answer
    assert not {r["family"] for r in train+new}&{r["family"] for r in audit if r["kind"]=="unseen_family"}
    return train,new,copy,od+nd,oa+na,newdev,newaudit
