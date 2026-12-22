"""Original C#/C++ arithmetic tasks and strictly restricted native execution.

Generated functions can only return a pure expression over declared scalar parameters.
A full grammar/type/range check rejects all calls, attributes, loops, imports,
directives, pointers, comments and access to external resources. Verified
expressions are embedded into a trusted compilation harness. Native executables
are run with time and CPU limits. No generated code is run outside this subset.
"""
import json,re,subprocess,tempfile,os,resource,shutil
from pathlib import Path
LANGS=("csharp","cpp")
def specs():
    common=[
      ("add","int",("a","b"),"сумму a и b","the sum of a and b","a + b",lambda a,b:a+b,[[-5,2],[0,0],[12,-8],[9,11]]),
      ("subtract","int",("a","b"),"разность a минус b","a minus b","a - b",lambda a,b:a-b,[[8,2],[-5,7],[0,0],[12,-9]]),
      ("multiply","int",("a","b"),"произведение a и b","the product of a and b","a * b",lambda a,b:a*b,[[3,8],[-1,11],[0,7],[-5,-4]]),
      ("max","int",("a","b"),"большее из a и b","the larger of a and b","a > b ? a : b",max,[[5,1],[-3,-7],[6,6],[0,-9]]),
      ("min","int",("a","b"),"меньшее из a и b","the smaller of a and b","a < b ? a : b",min,[[5,1],[-3,-7],[6,6],[0,-9]]),
      ("abs","int",("x",),"модуль x","the absolute value of x","x < 0 ? -x : x",abs,[[-9],[0],[16],[-100]]),
      ("square","int",("x",),"квадрат x","the square of x","x * x",lambda x:x*x,[[-3],[0],[7],[-11]]),
      ("even","bool",("x",),"true, если x чётное, иначе false","whether x is even","x % 2 == 0",lambda x:x%2==0,[[-2],[-3],[0],[7]]),
      ("positive","bool",("x",),"true, если x положительное","whether x is positive","x > 0",lambda x:x>0,[[-2],[0],[5],[18]]),
      ("sign","int",("x",),"1 для положительного x и -1 для отрицательного, иначе 0","1 for positive x, -1 for negative x, otherwise 0","x > 0 ? 1 : (x < 0 ? -1 : 0)",lambda x:(x>0)-(x<0),[[-2],[0],[5],[-18]]),
      ("equal","bool",("a","b"),"true, если a равно b","whether a equals b","a == b",lambda a,b:a==b,[[1,1],[2,1],[-2,-2],[0,1]]),
      ("both_positive","bool",("a","b"),"true, если оба числа положительные","whether both values are positive","a > 0 && b > 0",lambda a,b:a>0 and b>0,[[1,1],[-2,1],[0,3],[-1,-3]]),
      ("either_positive","bool",("a","b"),"true, если хотя бы одно число положительное","whether either value is positive","a > 0 || b > 0",lambda a,b:a>0 or b>0,[[1,1],[-2,1],[0,3],[-1,-3]]),
      ("clamp_zero","int",("x",),"x, если x неотрицательное, иначе 0","x if nonnegative, otherwise zero","x < 0 ? 0 : x",lambda x:max(0,x),[[-7],[0],[4],[100]]),
      ("sum3","int",("a","b","c"),"сумму a, b и c","the sum of a, b and c","a + b + c",lambda a,b,c:a+b+c,[[1,2,3],[-4,3,6],[0,0,0],[10,10,-10]]),
      ("average2","int",("a","b"),"целое среднее a и b с округлением к нулю","integer average of a and b rounded toward zero","(a + b) / 2",lambda a,b:int((a+b)/2),[[1,2],[-4,3],[0,0],[10,-5]]),
      ("not_equal","bool",("a","b"),"true, если a и b различаются","whether a differs from b","a != b",lambda a,b:a!=b,[[1,1],[2,1],[-2,-2],[0,1]]),
      ("not_negative","bool",("x",),"true, если x неотрицательное","whether x is nonnegative","x >= 0",lambda x:x>=0,[[-2],[0],[5],[18]]),
    ]
    return common
def param(n):
    return [
      ("add_k","int",("x",),f"x плюс {n}",f"x plus {n}",f"x + {n}",lambda x:x+n,[[-7],[0],[12],[100]]),
      ("sub_k","int",("x",),f"x минус {n}",f"x minus {n}",f"x - {n}",lambda x:x-n,[[-7],[0],[12],[100]]),
      ("mul_k","int",("x",),f"x умножить на {n}",f"x multiplied by {n}",f"x * {n}",lambda x:x*n,[[-7],[0],[12],[100]]),
      ("greater_k","bool",("x",),f"true, если x больше {n}",f"whether x exceeds {n}",f"x > {n}",lambda x:x>n,[[n-1],[n],[n+1],[-7]]),
      ("less_k","bool",("x",),f"true, если x меньше {n}",f"whether x is less than {n}",f"x < {n}",lambda x:x<n,[[n-1],[n],[n+1],[-7]]),
      ("divisible_k","bool",("x",),f"true, если x делится на {n} без остатка",f"whether x is divisible by {n}",f"x % {n} == 0",lambda x:x%n==0,[[n],[n+1],[0],[-n]]),
      ("clamp_upper_k","int",("x",),f"x, если x не больше {n}, иначе {n}",f"x capped at {n}",f"x > {n} ? {n} : x",lambda x:min(x,n),[[n-1],[n],[n+1],[-7]]),
    ]
def unseen(dev=False):
    if dev:return [
      ("abs_difference","int",("a","b"),"модуль разности a и b","absolute difference of a and b","a > b ? a-b : b-a",lambda a,b:abs(a-b),[[-5,2],[0,0],[12,-8],[9,11]]),
      ("odd","bool",("x",),"true, если x нечётное","whether x is odd","x % 2 != 0",lambda x:x%2!=0,[[-2],[-3],[0],[7]]),
      ("in_range","bool",("x",),"true, если x от 1 до 10 включительно","whether x is between 1 and 10 inclusive","x >= 1 && x <= 10",lambda x:1<=x<=10,[[0],[1],[10],[11]]),
    ]
    return [
      ("square_difference","int",("a","b"),"квадрат разности a и b","the square of the difference of a and b","(a-b)*(a-b)",lambda a,b:(a-b)**2,[[-5,2],[0,0],[12,-8],[9,11]]),
      ("sum_positive","bool",("a","b"),"true, если сумма a и b больше нуля","whether a plus b is positive","a+b>0",lambda a,b:a+b>0,[[-5,2],[0,0],[12,-8],[-9,11]]),
      ("max_three","int",("a","b","c"),"наибольшее из a, b и c","the maximum of a, b and c","a>b ? (a>c?a:c) : (b>c?b:c)",max,[[1,2,3],[9,2,3],[1,8,2],[-5,-2,-3]]),
      ("both_even","bool",("a","b"),"true, если a и b оба чётные","whether both a and b are even","a%2==0 && b%2==0",lambda a,b:a%2==0 and b%2==0,[[2,4],[1,2],[-2,-4],[0,3]]),
      ("clamp_range","int",("x",),"x, ограниченный диапазоном от 0 до 10","x clamped to range 0 through 10","x<0?0:(x>10?10:x)",lambda x:max(0,min(10,x)),[[-5],[0],[7],[20]]),
      ("distance_origin","int",("a","b"),"сумму квадратов a и b","the sum of squares of a and b","a*a+b*b",lambda a,b:a*a+b*b,[[1,2],[-2,3],[0,0],[-9,-1]]),
    ]
RUT=["Напиши чистую функцию {sig} на {lang}: верни {desc}. Только код.",
"Реализуй на {lang} {sig}. Результат — {desc}. Без объяснений.",
"Требуется короткая функция {sig} ({lang}), которая возвращает {desc}.",
"Дай тело полной функции {sig} на {lang}, чтобы получить {desc}.",
"Задача на {lang}: функция {sig} должна возвращать {desc}. Код без Markdown."]
ENT=["Write a pure {lang} function {sig} returning {desc}. Code only.",
"Implement {sig} in {lang}; return {desc}. No explanation.",
"Provide a complete {lang} function {sig} that computes {desc}.",
"Implement a single {lang} function with signature {sig} to return {desc}."]
def signature(lang,ret,args):
    return ("static " if lang=="csharp" else "")+ret+" "+("Solve" if lang=="csharp" else "solve")+"("+", ".join("int "+a for a in args)+")"
def rec(lang,spec,p,split,kind):
    family,ret,args,ru,en,expr,fn,inputs=spec;sig=signature(lang,ret,args)
    return dict(lang=lang,family=family,split=split,kind=kind,ret=ret,args=list(args),prompt=p.format(lang="C#" if lang=="csharp" else "C++",sig=sig,desc=ru if p in RUT else en),
      answer=f"{sig} {{\n    return {expr};\n}}",tests=[dict(args=x,expected=fn(*x)) for x in inputs])
def build_native():
    train=[];dev=[];audit=[]
    sp=specs()+[s for n in list(range(2,31))+[32,36,40,44,48,50,60,64,80,100] for s in param(n)]
    for lang in LANGS:
        for s in sp:
            for p in RUT[:4]+ENT[:3]:train.append(rec(lang,s,p,"train","seen_family"))
        for s in param(31)[:4]+unseen(True):dev.append(rec(lang,s,RUT[4],"dev","unseen_family" if s[0] in {x[0] for x in unseen(True)} else "unseen_constant"))
        for s in param(37)[3:]+unseen(False):audit.append(rec(lang,s,ENT[3],"audit","unseen_family" if s[0] in {x[0] for x in unseen(False)} else "unseen_constant"))
    assert not {r["prompt"] for r in train}&{r["prompt"] for r in dev+audit}
    assert not {r["answer"] for r in train}&{r["answer"] for r in dev+audit}
    assert not {r["family"] for r in train}&{r["family"] for r in dev+audit if r["kind"]=="unseen_family"}
    return train,dev,audit
TOKEN=re.compile(r"\s*(\d+|[A-Za-z_][A-Za-z0-9_]*|&&|\|\||==|!=|<=|>=|[()+*/%?!:<>=-])")
PRE={"||":1,"&&":2,"==":3,"!=":3,"<":4,"<=":4,">":4,">=":4,"+":5,"-":5,"*":6,"/":6,"%":6}
def parse_expression(s,names,ret):
    if not s.strip() or len(s)>400:raise ValueError("expression length")
    if any(x in s for x in ("++","--","//","/*","*/","**")):raise ValueError("forbidden adjacent operators")
    tokens=[];end=0
    while end<len(s):
        if not s[end:].strip():break
        m=TOKEN.match(s,end)
        if not m:raise ValueError("invalid token")
        tokens.append(m.group(1));end=m.end()
    if len(tokens)>100:raise ValueError("too complex")
    i=0
    def take():
        nonlocal i
        if i>=len(tokens):raise ValueError("unexpected end")
        t=tokens[i];i+=1;return t
    def peek():return tokens[i] if i<len(tokens) else None
    def expr(minimum=0):
        t=take()
        if t in ("+","-","!"):
            a=expr(7);typ="bool" if t=="!" else "int"
            if a[0]!=typ:raise ValueError("operand type")
            left=(typ,t,a)
        elif t=="(":
            left=expr()
            if take()!=")":raise ValueError("paren")
        elif t.isdigit():
            if len(t)>7 or int(t)>1000000 or len(t)>1 and t.startswith("0"):raise ValueError("constant bound")
            left=("int","literal",int(t))
        elif t in ("true","false"):left=("bool","literal",t=="true")
        elif t in names:left=("int","name",t)
        else:raise ValueError("unknown variable")
        while peek() in PRE and PRE[peek()]>=minimum:
            op=take();right=expr(PRE[op]+1)
            if op in ("&&","||"):
                if left[0]!=right[0] or left[0]!="bool":raise ValueError("logical type")
                typ="bool"
            elif op in ("==","!="):
                if left[0]!=right[0]:raise ValueError("equality type")
                typ="bool"
            else:
                if left[0]!=right[0] or left[0]!="int":raise ValueError("arithmetic type")
                typ="bool" if op in ("<","<=",">",">=") else "int"
            left=(typ,op,left,right)
        if minimum==0 and peek()=="?":
            take();a=expr()
            if take()!=":":raise ValueError("ternary")
            b=expr()
            if left[0]!="bool" or a[0]!=b[0]:raise ValueError("ternary type")
            left=(a[0],"?:",left,a,b)
        return left
    node=expr()
    if i!=len(tokens) or node[0]!=ret:raise ValueError("return type / trailing token")
    return node
def interpret(t,env):
    typ,op,*a=t
    if op=="literal":return a[0]
    if op=="name":return env[a[0]]
    if op=="?:":return interpret(a[1] if interpret(a[0],env) else a[2],env)
    if op in ("!","+","-") and len(a)==1:
        v=interpret(a[0],env);out=(not v) if op=="!" else +v if op=="+" else -v
    else:
        l=interpret(a[0],env)
        if op=="&&":return l and interpret(a[1],env)
        if op=="||":return l or interpret(a[1],env)
        r=interpret(a[1],env)
        if op in ("/","%"):
            if not r:raise ValueError("division by zero")
            q=abs(l)//abs(r)*(1 if l*r>=0 else -1);out=q if op=="/" else l-q*r
        else:out={"+":lambda:l+r,"-":lambda:l-r,"*":lambda:l*r,"<":lambda:l<r,"<=":lambda:l<=r,">":lambda:l>r,">=":lambda:l>=r,"==":lambda:l==r,"!=":lambda:l!=r}[op]()
    if type(out)==int and not -2147483648<=out<=2147483647:raise ValueError("integer overflow")
    return out
def validate(code,row):
    code=code.strip()
    if len(code)>1500:raise ValueError("code length")
    sig=signature(row["lang"],row["ret"],row["args"])
    # Match exact signature with flexible whitespace, but no other generated statements.
    pat=(r"static\s+" if row["lang"]=="csharp" else "")+row["ret"]+r"\s+"+("Solve" if row["lang"]=="csharp" else "solve")+r"\s*\(\s*"+r"\s*,\s*".join(r"int\s+"+re.escape(a) for a in row["args"])+r"\s*\)"
    m=re.fullmatch(pat+r"\s*\{\s*return\s+([^;{}]+);\s*\}",code)
    if not m:raise ValueError("unsupported source shape")
    expr=m.group(1).strip();tree=parse_expression(expr,row["args"],row["ret"])
    # Validate AST and all bounded integer operations; only verified pure expression is compiled.
    for test in row["tests"]:interpret(tree,dict(zip(row["args"],test["args"]))) # reject overflow/div-zero
    return expr
def native_eval(items,language,allow_missing=False,compile_only=False):
    results=[dict(syntax=False,compiled=False,passed=False,tests_passed=0,tests_total=len(r["tests"]),execution_available=not compile_only) for _,r in items]
    valid=[]
    for i,(code,row) in enumerate(items):
        try:expr=validate(code,row);results[i]["syntax"]=True;valid.append((i,expr,row))
        except (ValueError,TypeError,KeyError,RecursionError):pass
    if not valid:return results
    cmd="dotnet" if language=="csharp" else "g++"
    if not shutil.which(cmd):
        if allow_missing:
            for r in results:r["execution_available"]=False
            return results
        raise RuntimeError("native compiler missing "+cmd)
    def lit(x):return str(x).lower()
    functions=[];calls=[]
    for i,expr,r in valid:
        signature1=signature(language,r["ret"],r["args"]).replace("Solve(" if language=="csharp" else "solve(",f"f{i}(")
        functions.append(signature1+" { return "+expr+"; }")
        for j,t in enumerate(r["tests"]):
            cmp=f"f{i}("+",".join(map(lit,t["args"]))+") == "+lit(t["expected"])
            calls.append(f'Console.WriteLine("{i}:{j}:" + ({cmp} ? "1" : "0"));' if language=="csharp" else f'std::cout << "{i}:{j}:" << ({cmp} ? "1" : "0") << "\\n";')
    with tempfile.TemporaryDirectory(prefix="lexia-native-") as raw:
        p=Path(raw);env={"PATH":os.environ["PATH"],"HOME":raw,"TMPDIR":raw,"DOTNET_ROOT":os.environ.get("DOTNET_ROOT","/usr/share/dotnet"),"DOTNET_CLI_HOME":raw,"DOTNET_NOLOGO":"1","DOTNET_SKIP_FIRST_TIME_EXPERIENCE":"1","DOTNET_CLI_TELEMETRY_OPTOUT":"1","DOTNET_GCHeapHardLimit":"0x10000000","DOTNET_EnableDiagnostics":"0","COMPlus_EnableDiagnostics":"0","DOTNET_MULTILEVEL_LOOKUP":"0"}
        if language=="csharp":
            (p/"Lexia.csproj").write_text('<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType><TargetFramework>net8.0</TargetFramework><ImplicitUsings>disable</ImplicitUsings><NuGetAudit>false</NuGetAudit></PropertyGroup></Project>')
            (p/"NuGet.Config").write_text('<configuration><packageSources><clear/></packageSources></configuration>')
            (p/"Program.cs").write_text("using System; class Program {\n"+"\n".join(functions)+"\nstatic void Main(){\n"+"\n".join(calls)+"\n}}")
            # Invoke the installed official SDK Roslyn directly: no package restore,
            # network access or repeated MSBuild startup after PyTorch allocation.
            root=Path(env["DOTNET_ROOT"])
            sdk=sorted(root.glob("sdk/8.0.*/Roslyn/bincore/csc.dll"),key=lambda x:tuple(int(y) for y in x.parents[2].name.split(".")))
            packs=sorted(root.glob("packs/Microsoft.NETCore.App.Ref/8.0.*/ref/net8.0"),key=lambda x:tuple(int(y) for y in x.parents[1].name.split(".")))
            if not sdk or not packs:raise RuntimeError("installed .NET 8 compiler/reference assemblies missing")
            refs=["-r:"+str(f) for f in sorted(packs[-1].glob("*.dll"))]
            (p/"Lexia.runtimeconfig.json").write_text(json.dumps({"runtimeOptions":{"tfm":"net8.0","framework":{"name":"Microsoft.NETCore.App","version":"8.0.0"}}}))
            build=["dotnet",str(sdk[-1]),"-nologo","-noconfig","-nostdlib+","-target:exe","-out:Lexia.dll",*refs,"Program.cs"]
            run=["dotnet",str(p/"Lexia.dll")]
        else:
            (p/"main.cpp").write_text("#include <iostream>\n"+"\n".join(functions)+"\nint main(){\n"+"\n".join(calls)+"\n}")
            build=["g++","-std=c++17","-O0","-Wall","main.cpp","-o","lexia"];run=[str(p/"lexia")]
        b=subprocess.run(build,cwd=p,env=env,capture_output=True,timeout=45)
        if b.returncode:raise RuntimeError(f"Trusted {language} compile exit {b.returncode}: "+b.stderr.decode(errors="replace")[-1200:]+b.stdout.decode(errors="replace")[-1200:])
        for i,_,_ in valid:results[i]["compiled"]=True
        if compile_only:return results
        def limits():
            # The trusted .NET runtime needs a bounded private scratch area for startup/JIT.
            # Generated source cannot invoke any methods or access any OS resources;
            # its only possible behavior is arithmetic over scalar arguments.
            cpu=5 if language=="csharp" else 2
            resource.setrlimit(resource.RLIMIT_CPU,(cpu,cpu))
            # .NET code heap uses sparse anonymous executable mappings; the
            # 4GiB file-size cap still caused SIGXFSZ on a trusted reference.
            # Do not impose that incompatible runtime cap. Scalar expression
            # grammar prohibits ALL calls/I/O, and trusted wrapper writes only
            # a statically bounded number of short result lines.
            if language=="cpp":resource.setrlimit(resource.RLIMIT_FSIZE,(0,0))
            if language=="cpp":resource.setrlimit(resource.RLIMIT_AS,(192*1024*1024,192*1024*1024))
            resource.setrlimit(resource.RLIMIT_CORE,(0,0))
        proc=subprocess.run(run,cwd=p,env=env,capture_output=True,timeout=12 if language=="csharp" else 5,preexec_fn=limits)
        if proc.returncode:
            if language=="csharp" and allow_missing:
                print(f"LEXIA_CSHARP_EXEC_UNAVAILABLE exit={proc.returncode}: {proc.stderr.decode(errors='replace')[-1000:]}",flush=True)
                for r in results:r["execution_available"]=False
                return results
            raise RuntimeError(f"Restricted {language} harness exit {proc.returncode}: stderr={proc.stderr.decode(errors='replace')[-1600:]} stdout={proc.stdout.decode(errors='replace')[-400:]}")
        for line in proc.stdout.decode().splitlines():
            ii,j,ok=map(int,line.split(":"));results[ii]["tests_passed"]+=ok
        for i,_,r in valid:results[i]["passed"]=results[i]["tests_passed"]==len(r["tests"])
    return results
