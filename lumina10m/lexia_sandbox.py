"""Restricted generated Python evaluator. No imports, attributes, file/network calls or reflection.
Only a validated pure solve function is compiled in an isolated child with time/CPU/memory bounds.
The child receives JSON values only and a minimal numerical/list/string builtin set.
"""
import ast,json,sys,subprocess,resource
SAFE={"abs":abs,"min":min,"max":max,"sum":sum,"len":len,"sorted":sorted,"range":range,"enumerate":enumerate,"zip":zip,"int":int,"str":str,"bool":bool,"list":list,"all":all,"any":any}
NODES=(ast.Module,ast.FunctionDef,ast.arguments,ast.arg,ast.Return,ast.Assign,ast.AugAssign,ast.If,ast.For,ast.Expr,ast.Pass,ast.Break,ast.Continue,
 ast.Name,ast.Load,ast.Store,ast.Constant,ast.BinOp,ast.UnaryOp,ast.BoolOp,ast.Compare,ast.IfExp,ast.Subscript,ast.Slice,ast.List,ast.Tuple,
 ast.ListComp,ast.GeneratorExp,ast.comprehension,ast.Call,ast.Add,ast.Sub,ast.Mult,ast.Div,ast.FloorDiv,ast.Mod,ast.Pow,ast.UAdd,ast.USub,ast.Not,ast.And,ast.Or,
 ast.Eq,ast.NotEq,ast.Lt,ast.LtE,ast.Gt,ast.GtE,ast.In,ast.NotIn)
def validate(text):
    text=text.strip()
    if text.startswith("```python\n") and text.endswith("```"):text=text[10:-3].strip()
    if len(text)>3500:raise ValueError("code length")
    tree=ast.parse(text)
    if len(tree.body)!=1 or not isinstance(tree.body[0],ast.FunctionDef):raise ValueError("only one top-level function")
    f=tree.body[0]
    if f.name!="solve" or f.decorator_list or f.returns or f.args.defaults or f.args.kw_defaults or f.args.vararg or f.args.kwarg or f.args.kwonlyargs or f.args.posonlyargs:raise ValueError("signature")
    if len(f.args.args)>5 or any(a.annotation for a in f.args.args):raise ValueError("annotations")
    for n in ast.walk(tree):
        if not isinstance(n,NODES):raise ValueError("unsupported node "+type(n).__name__)
        if isinstance(n,ast.FunctionDef) and n is not f:raise ValueError("nested function")
        if isinstance(n,(ast.Name,ast.arg)):
            name=n.id if isinstance(n,ast.Name) else n.arg
            if name.startswith("_") or "__" in name:raise ValueError("private name")
        if isinstance(n,ast.Call) and (not isinstance(n.func,ast.Name) or n.func.id not in SAFE or n.keywords):raise ValueError("call not whitelisted")
        if isinstance(n,ast.Constant) and (not isinstance(n.value,(int,float,str,bool,type(None))) or isinstance(n.value,str) and len(n.value)>500):raise ValueError("constant")
    if sum(1 for _ in ast.walk(tree))>250:raise ValueError("too complex")
    return tree
def child():
    # Trusted evaluator sets limits before generated code; no external resources exposed.
    resource.setrlimit(resource.RLIMIT_CPU,(1,1))
    resource.setrlimit(resource.RLIMIT_AS,(192*1024*1024,192*1024*1024))
    resource.setrlimit(resource.RLIMIT_FSIZE,(0,0))
    resource.setrlimit(resource.RLIMIT_NOFILE,(3,3))
    req=json.load(sys.stdin);tree=validate(req["code"])
    env={"__builtins__":SAFE};exec(compile(tree,"<restricted-lexia>","exec"),env,env)
    rows=[]
    for test in req["tests"]:
        try:
            actual=env["solve"](*test["args"])
            # Strict result type avoids True == 1 false positive.
            passed=type(actual)==type(test["expected"]) and actual==test["expected"]
            rows.append(bool(passed))
        except BaseException:rows.append(False)
    print(json.dumps({"passed":all(rows),"tests_passed":sum(rows),"tests_total":len(rows)}))
def evaluate_code(code,tests):
    result=dict(syntax=False,safe=False,passed=False,tests_passed=0,tests_total=len(tests))
    try:ast.parse(code.strip());result["syntax"]=True
    except (SyntaxError,ValueError):return result
    try:validate(code);result["safe"]=True
    except (SyntaxError,ValueError):return result
    try:
        # Never pass code as CLI source, only data. Isolated interpreter, restrictive AST and builtins.
        p=subprocess.run([sys.executable,"-I","-S",__file__,"--child"],input=json.dumps({"code":code,"tests":tests}),text=True,capture_output=True,timeout=2.5,env={"PATH":"/usr/bin:/bin","LANG":"C.UTF-8"},check=False)
        if p.returncode==0:result.update(json.loads(p.stdout))
    except (subprocess.TimeoutExpired,ValueError):pass
    return result
if __name__=="__main__":
    if sys.argv[1:]==["--child"]:child()
