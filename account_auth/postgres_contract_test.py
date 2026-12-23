"""Equivalent HTTP account contract on real disposable PostgreSQL; no production DB."""
import hashlib,json,os,secrets,sqlite3,subprocess,sys,tempfile,time,urllib.request,urllib.error
from pathlib import Path
from contextlib import contextmanager
from postgres_store import PostgresStore
from psycopg.conninfo import conninfo_to_dict

BASE=Path(__file__).parent
checks=[]
def verify(name,condition):
    assert condition,name
    checks.append(name);print("PASS",name,flush=True)
@contextmanager
def running(db,registration=True,ttl=120):
    args=[sys.executable,str(BASE/"auth_server.py"),"--postgres","--allow-local-postgres-test","--port","0","--ttl",str(ttl),"--rate-limit","3","--rate-window","3600"]
    if registration:args.append("--allow-test-registration")
    proc=subprocess.Popen(args,env={**os.environ,"CEREBRA_DATABASE_URL":db},stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    try:
        ready=proc.stdout.readline().strip()
        assert ready.startswith("READY "),ready
        port=int(ready.split()[1])
        def request(method,path,body=None,token=None):
            data=json.dumps(body).encode() if body is not None else (b"{}" if method=="POST" else None)
            headers={"Content-Type":"application/json"} if data is not None else {}
            if token:headers["Authorization"]="Bearer "+token
            req=urllib.request.Request(f"http://127.0.0.1:{port}"+path,data=data,headers=headers,method=method)
            try:
                with urllib.request.urlopen(req,timeout=10) as r:
                    return r.status,json.loads(r.read()),r.headers
            except urllib.error.HTTPError as e:return e.code,json.loads(e.read()),e.headers
        yield request
    finally:
        proc.terminate()
        try:out,err=proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:proc.kill();out,err=proc.communicate()
        # stdout READY line consumed; no request logs, no credential traces.
        assert not out.strip() and not err.strip(), "unexpected server logs"
def login(req,user,pw):
    s,r,_=req("POST","/auth/login",{"username":user,"password":pw});assert s==200
    return r
def main():
    with tempfile.TemporaryDirectory(prefix="cerebra-auth-test-") as tmp:
        db=os.environ.get("CEREBRA_PG_CONTRACT_URL", "");cfg=conninfo_to_dict(db)
        if cfg.get("host") not in ("127.0.0.1","localhost","::1") or not cfg.get("dbname","").startswith("cerebra_test_"):raise SystemExit("fresh isolated loopback contract DB required")
        pw=secrets.token_urlsafe(24);adminpw=secrets.token_urlsafe(24);ownerpw=secrets.token_urlsafe(24)
        store=PostgresStore(db,allow_local_test=True)
        with store.db() as c:
            if c.execute("SELECT COUNT(*) AS n FROM accounts").fetchone()["n"]:raise SystemExit("contract DB must be empty")
        store.create_account("dummy-admin",adminpw,"admin");store.create_account("dummy-owner",ownerpw,"owner")
        from auth_server import APIError
        try:store.create_account("dummy-owner2",ownerpw,"owner");raise AssertionError("second owner created")
        except APIError as e:verify("unique local owner bootstrap",e.status==409)
        with running(db) as req:
            s,r,h=req("GET","/health")
            verify("health says prototype only, not inference",s==200 and r["model_inference"] is False)
            s,r,_=req("POST","/auth/register",{"username":"dummy-alice","password":pw})
            verify("public test registration creates a regular account",s==201 and r["username"]=="dummy-alice" and "token" not in r)
            verify("second dummy registration",req("POST","/auth/register",{"username":"dummy-bob","password":pw})[0]==201)
            verify("duplicate name rejected",req("POST","/auth/register",{"username":"DUMMY-ALICE","password":pw})[0]==409)
            verify("registration cannot set administrator role",req("POST","/auth/register",{"username":"dummy-eve","password":pw,"role":"admin"})[0]==400)
            verify("registration cannot set owner role",req("POST","/auth/register",{"username":"dummy-eve","password":pw,"role":"owner"})[0]==400)
            verify("short password rejected",req("POST","/auth/register",{"username":"dummy-eve","password":"short"})[0]==400)
            a1=login(req,"dummy-alice",pw);a2=login(req,"dummy-alice",pw);b=login(req,"dummy-bob",pw);adm=login(req,"dummy-admin",adminpw);owner=login(req,"dummy-owner",ownerpw)
            t1,t2,tb,ta,to=(x["token"] for x in (a1,a2,b,adm,owner))
            verify("cryptographic tokens unique and returned once with expiry",len({t1,t2,tb,ta,to})==5 and all(x.startswith("cbr_") and len(x)==47 for x in (t1,t2,tb,ta,to)) and a1["expires_at"]>int(time.time()))
            s,r,h=req("GET","/auth/me",token=t1)
            verify("bearer authenticates Alice with user role",s==200 and r["username"]=="dummy-alice" and r["role"]=="user" and h.get("Cache-Control")=="no-store")
            verify("invalid or absent bearer blocked",req("GET","/auth/me")[0]==401 and req("GET","/auth/me",token="bad-token")[0]==401)
            verify("credentials do not expose account existence",req("POST","/auth/login",{"username":"dummy-alice","password":"bad"})[:2]==req("POST","/auth/login",{"username":"dummy-none","password":"bad"})[:2])
            s,r,_=req("GET","/auth/tokens",token=t1)
            verify("list only token IDs and metadata, not secrets",s==200 and {x["id"] for x in r["tokens"]}=={a1["token_id"],a2["token_id"]} and all(set(x)=={"id","created_at","expires_at","revoked_at"} for x in r["tokens"]))
            verify("model route denied without key",req("POST","/v1/chat",{})[0]==401)
            verify("model gate accepted but no actual generation",req("POST","/v1/chat",{},t1)[:2]==(200,{"authorized":True,"model_inference":False,"mode":"local_auth_prototype_only","route":"/v1/chat"}))
            verify("second token uses same account rate bucket",req("POST","/v1/images/generate",{},t2)[0]==200)
            verify("third model request allowed across alias",req("POST","/v1/chat/completions",{},t1)[0]==200)
            verify("fourth model request 429 across tokens and routes",req("POST","/generate",{},t2)[0]==429)
            verify("Bob has independent rate bucket",req("POST","/v1/chat",{},tb)[0]==200)
            verify("owner identity authenticated from server role",req("GET","/auth/me",token=to)[1]["role"]=="owner")
            verify("regular account sees shared usage and remaining",req("GET","/auth/limits",token=t2)[1]=={"unlimited":False,"limit":3,"window_seconds":3600,"used":3,"remaining":0})
            verify("user and admin cannot disable own limits",req("POST","/owner/limits/self",{"unlimited":True},t2)[0]==403 and req("POST","/owner/limits/self",{"unlimited":True},ta)[0]==403)
            verify("owner toggle accepts only boolean",req("POST","/owner/limits/self",{"unlimited":1},to)[0]==400)
            verify("owner alone may disable own limit",req("POST","/owner/limits/self",{"unlimited":True},to)[1]["unlimited"] is True)
            verify("unlimited owner can exceed finite default via same routes",all(req("POST","/v1/chat",{},to)[0]==200 for _ in range(5)))
            verify("owner unlimited usage visible, remaining is null",req("GET","/auth/limits",token=to)[1]=={"unlimited":True,"limit":None,"window_seconds":3600,"used":5,"remaining":None})
            verify("owner can re-enable own limit without resetting usage",req("POST","/owner/limits/self",{"unlimited":False},to)[1]["remaining"]==0 and req("POST","/v1/chat",{},to)[0]==429)
            verify("admin cannot set owner limit or unlimited",req("POST","/admin/accounts/limits",{"username":"dummy-owner","limit":600},ta)[0]==403)
            verify("regular user cannot set limit",req("POST","/admin/accounts/limits",{"username":"dummy-bob","limit":5},tb)[0]==403)
            verify("admin limit validation excludes zero and bool",req("POST","/admin/accounts/limits",{"username":"dummy-bob","limit":0},ta)[0]==400 and req("POST","/admin/accounts/limits",{"username":"dummy-bob","limit":True},ta)[0]==400)
            verify("administrator sets another regular account finite limit",req("POST","/admin/accounts/limits",{"username":"dummy-bob","limit":2},ta)[:2]==(200,{"username":"dummy-bob","limit":2,"unlimited":False}))
            verify("Bob limit enforced without resetting previous usage",req("GET","/auth/limits",token=tb)[1]["remaining"]==1 and req("POST","/generate",{},tb)[0]==200 and req("POST","/v1/chat",{},tb)[0]==429)
            verify("owner cannot grant unlimited to another account",req("POST","/admin/accounts/limits",{"username":"dummy-bob","limit":None},to)[0]==400)
            verify("third dummy registration for concurrency",req("POST","/auth/register",{"username":"dummy-charlie","password":pw})[0]==201)
            c1=login(req,"dummy-charlie",pw);c2=login(req,"dummy-charlie",pw)
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=8) as pool:
                status=list(pool.map(lambda i:req("POST","/v1/chat",{},(c1 if i%2 else c2)["token"])[0],range(12)))
            verify("atomic rate enforcement under 12 simultaneous requests",status.count(200)==3 and status.count(429)==9)
            verify("ordinary user cannot ban another account",req("POST","/admin/accounts/block",{"username":"dummy-bob"},t2)[0]==403)
            verify("cannot revoke token owned by another user",req("POST","/auth/tokens/revoke",{"token_id":b["token_id"]},t2)[0]==404)
            verify("Bob token remains valid",req("GET","/auth/me",token=tb)[0]==200)
            verify("one Alice token revoked",req("POST","/auth/tokens/revoke",{"token_id":a1["token_id"]},t2)[0]==200)
            verify("revocation invalidates only selected token",req("GET","/auth/me",token=t1)[0]==401 and req("GET","/auth/me",token=t2)[0]==200)
            a3=login(req,"dummy-alice",pw);t3=a3["token"]
            verify("admin cannot block administrator",req("POST","/admin/accounts/block",{"username":"dummy-admin"},ta)[0]==403)
            s,r,_=req("POST","/admin/accounts/block",{"username":"dummy-alice"},ta)
            verify("administrator ban revokes every remaining Alice token",s==200 and r["blocked"] and r["revoked_tokens"]==2)
            verify("ban blocks all tokens on every route",all(req("GET","/auth/me",token=t)[0]==401 and req("POST","/v1/chat",{},t)[0]==401 for t in (t1,t2,t3)))
            verify("blocked account cannot mint new token",req("POST","/auth/login",{"username":"dummy-alice","password":pw})[0]==401)
            verify("ban does not affect Bob",req("GET","/auth/me",token=tb)[0]==200)
            verify("regular user cannot read admin audit",req("GET","/admin/audit",token=tb)[0]==403)
            events=req("GET","/admin/audit",token=ta)[1]["events"]
            verify("admin audit records actor target and changes",len(events)==4 and {x["action"] for x in events}=={"owner_limit_changed","account_limit_changed","account_blocked"} and all(set(x)=={"created_at","actor_id","target_id","action","detail"} for x in events))
            verify("owner can read same audit",req("GET","/admin/audit",token=to)[1]["events"]==events)
            # Inspect database using dummy-only values, never print them.
            with store.db() as c:
                rows=list(c.execute("SELECT username,password_salt,password_digest FROM accounts ORDER BY username"))
                ap=next(r for r in rows if r["username"]=="dummy-alice");bp=next(r for r in rows if r["username"]=="dummy-bob")
                digests=[r["digest"] for r in c.execute("SELECT digest FROM tokens")]
                verify("same dummy password stored as different salted digests",ap["password_salt"]!=bp["password_salt"] and ap["password_digest"]!=bp["password_digest"] and len(ap["password_digest"])==32)
                verify("only SHA256 token digests stored",all(hashlib.sha256(t.encode()).digest() in digests for t in (t1,t2,t3,tb,ta,to,c1["token"],c2["token"])) and all(len(d)==32 for d in digests))
            with store.db() as c:
                all_bytes=repr([list(c.execute("SELECT * FROM "+table)) for table in ("accounts","tokens","audit_events","rate_buckets")]).encode()
            verify("no plaintext passwords or API tokens in logical DB rows (not physical disk/WAL)",all(s.encode() not in all_bytes for s in (pw,adminpw,ownerpw,t1,t2,t3,tb,ta,to,c1["token"],c2["token"])))
        with running(db,registration=False) as req:
            verify("registration explicitly disabled by default",req("POST","/auth/register",{"username":"dummy-new","password":pw})[0]==403)
            verify("account/token persistence after process restart",req("GET","/auth/me",token=tb)[0]==200 and req("GET","/auth/me",token=t2)[0]==401 and req("POST","/auth/login",{"username":"dummy-alice","password":pw})[0]==401)
            verify("owner state and custom limit persist",req("GET","/auth/limits",token=to)[1]["unlimited"] is False and req("GET","/auth/limits",token=tb)[1]["limit"]==2 and len(req("GET","/admin/audit",token=to)[1]["events"])==4)
        with running(db,registration=False,ttl=1) as req:
            expiry=login(req,"dummy-bob",pw);te=expiry["token"]
            verify("short-lived token initially authenticated",req("GET","/auth/me",token=te)[0]==200)
            time.sleep(2.1)
            verify("token expiry blocks subsequent request",req("GET","/auth/me",token=te)[0]==401)
        verify("all HTTP server processes exited without request logs",True)
    Path(BASE/"postgres-contract-result.json").write_text(json.dumps({"passed":len(checks),"total":len(checks),"tests":checks,"scope":"dummy identities; disposable loopback PostgreSQL; loopback HTTP; actual model inference deliberately disabled"},indent=2))
    print("TOTAL",len(checks),"/",len(checks))
if __name__=="__main__":main()

