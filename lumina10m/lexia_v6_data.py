"""Original variable-renamed, literal-copy, syntax-aware Lexia V6 data.
Preserves all older heldout prompts/answers/families and independent numeral values.
"""
import re,random
from .lexia_native import rec,RUT,ENT,LANGS,param,signature
from .lexia_v3_data import R3,E3,train_specs
from .lexia_v4_data import specs
from .lexia_v5_data import build_v5,HOLD5
HOLD6=HOLD5|{607,613,701,707,919,929,313,317}
NAMESETS=[("a","b","c","d"),("x","y","z","w"),("left","right","offset","limit"),("first","second","third","fourth"),("value","scale","step","bound"),("speed","time","count","size"),("p","q","r","s"),("m","n","k","j"),("input","factor","basis","cost"),("height","width","length","depth")]
DEVNAMES=[("alpha","beta","gamma","delta"),("red","green","blue","black")]
AUDITNAMES=[("north","east","south","west"),("origin","radius","sector","index")]
RN=["На {lang} напиши ровно функцию {sig}. Она должна вернуть {desc}. Скопируй сигнатуру полностью; только код.",
"Функция {sig} на {lang}: возвращает {desc}. Код без комментариев.",
"Реализуй вычисление на {lang} в функции {sig}: {desc}. Только полная функция."]
EN=["In {lang}, implement exactly {sig}. Return {desc}. Preserve every parameter name. Code only.",
"Write the complete function {sig} in {lang}, returning {desc}.",
"Implement {sig} using {lang}; compute {desc}. Give only the function."]
def rename(spec,names):
    fam,ret,args,ru,en,expr,fn,inputs=spec;names=names[:len(args)]
    m=dict(zip(args,names))
    def sub(s):return re.sub(r"\b(?:"+"|".join(re.escape(a) for a in args)+r")\b",lambda x:m[x.group()],s)
    return (fam,ret,tuple(names),sub(ru),sub(en),sub(expr),fn,inputs)
def named(lg,spec,p,split,kind):
    r=rec(lg,spec,RUT[0],split,kind)
    fam,ret,args,ru,en,*_=spec
    r["prompt"]=p.format(lang="C#" if lg=="csharp" else "C++",sig=signature(lg,ret,args),desc=ru if p in RN else en)
    return r
def novel(n,dev):
    t=[[1,2,3,4],[-5,2,9,-3],[0,0,0,0],[4,2,7,5],[n,1,-n,2],[9,9,9,9],[7,-3,4,-2]]
    p=[[1,2,3],[-5,2,9],[0,0,0],[4,2,7],[n,1,-n],[9,9,9],[7,-3,4]]
    if dev:return [
      ("a_plus_c_times_b","int",("a","b","c"),"сумму a и c умножить на b","the sum of a and c multiplied by b","(a+c)*b",lambda a,b,c:(a+c)*b,p),
      ("sum_compare_product_reverse","bool",("a","b","c","d"),"true, если произведение a и b больше суммы c и d","whether a times b exceeds c plus d","a*b>c+d",lambda a,b,c,d:a*b>c+d,t),
    ]
    return [
      ("c_times_diff_ab","int",("a","b","c"),"c умножить на разность a минус b","c multiplied by the difference a minus b","c*(a-b)",lambda a,b,c:c*(a-b),p),
      ("product_compare_products","bool",("a","b","c","d"),"true, если произведение a и b строго больше произведения c и d","whether a times b exceeds c times d","a*b>c*d",lambda a,b,c,d:a*b>c*d,t),
      ("conditional_eq_c","int",("a","b","c"),f"если a равно b, верни c плюс {n}, иначе c минус {n}",f"c plus {n} if a equals b, otherwise c minus {n}",f"a==b?c+{n}:c-{n}",lambda a,b,c:c+n if a==b else c-n,p),
      ("sum_two_scaled_diff","int",("a","b","c","d"),f"сумму a и b умножить на {n}, затем вычесть разность c минус d",f"a plus b multiplied by {n}, then subtract the difference c minus d",f"(a+b)*{n}-(c-d)",lambda a,b,c,d:(a+b)*n-(c-d),t),
    ]
def build_v6():
    old,previous,dialogues,od,oa,nd,na=build_v5()
    train=old+previous
    rng=random.Random(866);nums=[i for i in range(2,1000) if i not in HOLD6]
    new=[];copy=[]
    for lg in LANGS:
        for i in range(2600):
            n=rng.choice(nums);s=rng.choice(specs(n)+train_specs(n)+param(n))
            sp=rename(s,rng.choice(NAMESETS));new.append(named(lg,sp,rng.choice(RN+EN),"train","named_focus"))
        for n in nums:
            copy.append(dict(lang=lg,prompt=f"Copy this exact integer without any change: {n}.",answer=str(n),args=[],kind="copy"))
        for names in NAMESETS:
            for a in names:copy.append(dict(lang=lg,prompt=f"Copy this variable identifier exactly: {a}.",answer=a,args=[a],kind="copy"))
    seen=set();new=[r for r in new if (r["prompt"],r["answer"]) not in seen and not seen.add((r["prompt"],r["answer"]))]
    newdev=[];newaudit=[]
    for lg in LANGS:
        for s in novel(607,True):newdev.append(named(lg,rename(s,DEVNAMES[0]),RN[0],"dev","unseen_family"))
        for s in param(613)[:3]:newdev.append(named(lg,rename(s,DEVNAMES[1]),EN[0],"dev","unseen_constant"))
        for s in novel(707,False):newaudit.append(named(lg,rename(s,AUDITNAMES[0]),EN[0],"audit","unseen_family"))
        for s in param(919)[2:5]:newaudit.append(named(lg,rename(s,AUDITNAMES[1]),RN[0],"audit","unseen_constant"))
    audit=od+oa+nd+na+newdev+newaudit
    forbidden_prompt={r["prompt"] for r in audit};forbidden_answer={r["answer"] for r in audit}
    assert not {r["prompt"] for r in train+new+copy}&forbidden_prompt
    assert not {r["answer"] for r in train+new+copy}&forbidden_answer
    assert not {r["family"] for r in train+new}&{r["family"] for r in audit if r["kind"]=="unseen_family"}
    return train,new,copy,od+nd,oa+na,newdev,newaudit
