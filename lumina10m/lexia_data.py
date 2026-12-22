"""Original deterministic Python task generator; no copied code or external dataset."""
import random,hashlib,json
SPECS=[
("add","a, b","сумму a и b","the sum of a and b","a + b",lambda a,b:a+b,[[-5,2],[0,0],[12,-8],[9,11]]),
("subtract","a, b","разность a минус b","a minus b","a - b",lambda a,b:a-b,[[8,2],[-5,7],[0,0],[12,-9]]),
("multiply","a, b","произведение a и b","the product of a and b","a * b",lambda a,b:a*b,[[3,8],[-1,11],[0,7],[-5,-4]]),
("maximum","a, b","большее из a и b","the larger of a and b","max(a, b)",max,[[5,1],[-3,-7],[6,6],[0,-9]]),
("minimum","a, b","меньшее из a и b","the smaller of a and b","min(a, b)",min,[[5,1],[-3,-7],[6,6],[0,-9]]),
("absolute","x","модуль числа x","the absolute value of x","abs(x)",abs,[[-9],[0],[16],[-100]]),
("square","x","квадрат числа x","the square of x","x * x",lambda x:x*x,[[-3],[0],[7],[-11]]),
("sum_list","xs","сумму элементов списка xs","the sum of the elements in xs","sum(xs)",sum,[[[]],[[1,2,3]],[[-7,4,0]],[[12]]]),
("count_list","xs","количество элементов списка xs","the number of elements in xs","len(xs)",len,[[[]],[[1,2,3]],[[-7,4,0]],[[12]]]),
("maximum_list","xs","максимум непустого списка xs","the maximum in nonempty xs","max(xs)",max,[[[1,2,3]],[[-7,-4,-1]],[[12]],[[0,-5,9]]]),
("minimum_list","xs","минимум непустого списка xs","the minimum in nonempty xs","min(xs)",min,[[[1,2,3]],[[-7,-4,-1]],[[12]],[[0,-5,9]]]),
("reverse_list","xs","список xs в обратном порядке","xs in reverse order","xs[::-1]",lambda xs:xs[::-1],[[[]],[[1,2,3]],[[-7,4,0]],[[12]]]),
("sort_list","xs","отсортированный по возрастанию список xs","xs sorted in ascending order","sorted(xs)",sorted,[[[]],[[3,2,1]],[[-7,4,0]],[[12]]]),
("string_length","s","длину строки s","the length of string s","len(s)",len,[[""],["abc"],["hello!"],["ёж"]]),
("string_reverse","s","строку s в обратном порядке","s reversed","s[::-1]",lambda s:s[::-1],[[""],["abc"],["hello!"],["ёж"]]),
("string_join","a, b","соединение строк a и b","the concatenation of strings a and b","a + b",lambda a,b:a+b,[["a","b"],["","xyz"],["one"," two"],["ёж","!"]]),
("even","x","True, если число x чётное, иначе False","whether x is even","x % 2 == 0",lambda x:x%2==0,[[-2],[-3],[0],[7]]),
("positive","x","True, если x строго положительно","whether x is strictly positive","x > 0",lambda x:x>0,[[-2],[0],[5],[18]]),
("sign","x","1 при x больше нуля, -1 при x меньше нуля, иначе 0","1 for positive x, -1 for negative x, otherwise 0","1 if x > 0 else (-1 if x < 0 else 0)",lambda x:(x>0)-(x<0),[[-2],[0],[5],[-18]]),
("first","xs","первый элемент непустого списка xs","the first element of nonempty xs","xs[0]",lambda xs:xs[0],[[[1,2,3]],[[-7,-4,-1]],[[12]],[[0,-5,9]]]),
("last","xs","последний элемент непустого списка xs","the last element of nonempty xs","xs[-1]",lambda xs:xs[-1],[[[1,2,3]],[[-7,-4,-1]],[[12]],[[0,-5,9]]]),
("sum_squares","xs","сумму квадратов элементов xs","the sum of squares of elements in xs","sum(x*x for x in xs)",lambda xs:sum(x*x for x in xs),[[[]],[[1,2,3]],[[-7,4,0]],[[12]]]),
("double_list","xs","новый список с удвоенными элементами xs","a new list with every element doubled","[x * 2 for x in xs]",lambda xs:[x*2 for x in xs],[[[]],[[1,2,3]],[[-7,4,0]],[[12]]]),
("nonnegative","xs","элементы xs, которые не меньше нуля","the nonnegative elements of xs","[x for x in xs if x >= 0]",lambda xs:[x for x in xs if x>=0],[[[]],[[1,2,3]],[[-7,4,0]],[[12,-9]]]),
("count_positive","xs","число строго положительных элементов xs","the number of strictly positive elements in xs","sum(1 for x in xs if x > 0)",lambda xs:sum(1 for x in xs if x>0),[[[]],[[1,2,3]],[[-7,4,0]],[[12,-9]]]),
]
# Function expression variants with constants held out by number, not copied from train.
def param_specs(n):
    return [
("add_constant","x",f"x плюс {n}",f"x plus {n}",f"x + {n}",lambda x:x+n,[[-7],[0],[12],[100]]),
("subtract_constant","x",f"x минус {n}",f"x minus {n}",f"x - {n}",lambda x:x-n,[[-7],[0],[12],[100]]),
("multiply_constant","x",f"x умножить на {n}",f"x multiplied by {n}",f"x * {n}",lambda x:x*n,[[-7],[0],[12],[100]]),
("greater_than","x",f"True, если x больше {n}",f"whether x is greater than {n}",f"x > {n}",lambda x:x>n,[[n-1],[n],[n+1],[-7]]),
("multiple_of","x",f"True, если x делится на {n} без остатка",f"whether x is divisible by {n}",f"x % {n} == 0",lambda x:x%n==0,[[n],[n+1],[0],[-n]]),
("list_add","xs",f"новый список, прибавив {n} к каждому элементу xs",f"a list with {n} added to each element in xs",f"[x + {n} for x in xs]",lambda xs:[x+n for x in xs],[[[]],[[1,-2,3]],[[-7,4,0]],[[n]]]),
("list_filter_gt","xs",f"элементы xs, строго большие {n}",f"elements in xs strictly greater than {n}",f"[x for x in xs if x > {n}]",lambda xs:[x for x in xs if x>n],[[[]],[[n-1,n,n+1]],[[-7,4,0]],[[n+2]]]),
("list_count_lt","xs",f"число элементов xs, которые меньше {n}",f"the count of elements in xs less than {n}",f"sum(1 for x in xs if x < {n})",lambda xs:sum(1 for x in xs if x<n),[[[]],[[n-1,n,n+1]],[[-7,4,0]],[[n-2]]]),
("string_prefix","s",f"первые {n} символов строки s",f"the first {n} characters of s",f"s[:{n}]",lambda s:s[:n],[[""],["abc"],["abcdefghijklmnopqrstuv"],["ёж"]]),
("string_suffix","s",f"последние {n} символов строки s",f"the last {n} characters of s",f"s[-{n}:]",lambda s:s[-n:],[[""],["abc"],["abcdefghijklmnopqrstuv"],["ёж"]]),
]
DEV_UNSEEN=[
("absolute_diff","a, b","модуль разности a и b","the absolute difference between a and b","abs(a-b)",lambda a,b:abs(a-b),[[-5,2],[0,0],[12,-8],[9,11]]),
("sum_positive","xs","сумму строго положительных элементов xs","the sum of strictly positive elements in xs","sum(x for x in xs if x > 0)",lambda xs:sum(x for x in xs if x>0),[[[]],[[1,-2,3]],[[-7,-4,0]],[[12]]]),
("odd_filter","xs","только нечётные элементы xs","only odd elements in xs","[x for x in xs if x % 2 != 0]",lambda xs:[x for x in xs if x%2!=0],[[[]],[[1,2,3]],[[-7,4,0]],[[12]]]),
]
AUDIT_UNSEEN=[
("square_diff","a, b","квадрат разности a и b","the square of the difference between a and b","(a-b)*(a-b)",lambda a,b:(a-b)**2,[[-5,2],[0,0],[12,-8],[9,11]]),
("neg_sum","xs","сумму отрицательных элементов xs","the sum of negative elements in xs","sum(x for x in xs if x < 0)",lambda xs:sum(x for x in xs if x<0),[[[]],[[1,-2,3]],[[-7,-4,0]],[[12]]]),
("even_filter","xs","новый список только чётных элементов xs","a new list containing only even elements of xs","[x for x in xs if x % 2 == 0]",lambda xs:[x for x in xs if x%2==0],[[[]],[[1,2,3]],[[-7,4,0]],[[12]]]),
("palindrome","s","True, если строка s читается одинаково с обеих сторон","whether s is a palindrome","s == s[::-1]",lambda s:s==s[::-1],[[""],["aba"],["hello"],["топот"]]),
("range_diff","xs","разность максимума и минимума непустого xs","the difference between maximum and minimum of nonempty xs","max(xs)-min(xs)",lambda xs:max(xs)-min(xs),[[[3]],[[1,2,3]],[[-7,4,0]],[[12,-9]]]),
("edge_join","s","первый и последний символы непустой строки s, объединённые в строку","the first and last characters of nonempty s concatenated","s[0]+s[-1]",lambda s:s[0]+s[-1],[["a"],["abc"],["hello"],["ёж"]]),
]
RU=["Напиши Python-функцию solve({sig}), которая возвращает {desc}. Только код.",
"Требуется функция solve({sig}) на Python. Результат: {desc}. Без объяснений.",
"Реализуй solve({sig}) на Python: она должна вернуть {desc}. Ответь кодом.",
"Python, def solve({sig}): верни {desc}. Дай полную функцию.",
"Составь короткую функцию solve({sig}), возвращающую {desc}. Используй Python.",
"Напиши код Python. В solve({sig}) нужно получить {desc}."]
EN=["Write a Python function solve({sig}) returning {desc}. Code only.",
"Implement solve({sig}) in Python. Return {desc}.",
"Python task: define solve({sig}) to return {desc}. No explanation.",
"Give a complete Python function solve({sig}) that returns {desc}."]
def record(spec,prompt,split,kind):
    family,sig,ru,en,expr,fn,inputs=spec
    answer=f"def solve({sig}):\n    return {expr}"
    return dict(family=family,split=split,kind=kind,prompt=prompt,answer=answer,tests=[dict(args=x,expected=fn(*x)) for x in inputs])
def build():
    train=[];dev=[];audit=[]
    # Distinct constant partitions; the prompt/template heldout is also different.
    specs=SPECS+[s for n in list(range(2,31))+[32,36,40,44,48,50,60,64,80,100] for s in param_specs(n)]
    for spec in specs:
        _,sig,ru,en,*_=spec
        for p in RU[:5]:train.append(record(spec,p.format(sig=sig,desc=ru),"train","seen_family"))
        for p in EN[:3]:train.append(record(spec,p.format(sig=sig,desc=en),"train","seen_family"))
    for n in (31,43):
        for spec in param_specs(n)[:4]:
            _,sig,ru,en,*_=spec;dev.append(record(spec,RU[5].format(sig=sig,desc=ru),"dev","unseen_constant"))
    for spec in DEV_UNSEEN:
        _,sig,ru,en,*_=spec;dev.append(record(spec,EN[3].format(sig=sig,desc=en),"dev","unseen_family"))
    for n in (37,59):
        for spec in param_specs(n)[4:]:
            _,sig,ru,en,*_=spec;audit.append(record(spec,RU[5].format(sig=sig,desc=ru),"audit","unseen_constant"))
    for spec in AUDIT_UNSEEN:
        _,sig,ru,en,*_=spec;audit.append(record(spec,EN[3].format(sig=sig,desc=en),"audit","unseen_family"))
    prompts={r["prompt"] for r in train}
    assert not prompts&{r["prompt"] for r in dev+audit}
    train_src={r["answer"] for r in train}
    assert not train_src&{r["answer"] for r in dev+audit}
    assert not {r["family"] for r in train}&{r["family"] for r in dev+audit if r["kind"]=="unseen_family"}
    return train,dev,audit
