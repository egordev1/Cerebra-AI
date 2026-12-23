"""Cerebra account/token access prototype. Local test service, not a model gateway."""
import sys
import argparse, contextlib, getpass, hashlib, hmac, json, os, re, secrets, sqlite3, time, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

USERNAME=re.compile(r"^[a-z0-9][a-z0-9_.-]{2,31}$")
TOKEN=re.compile(r"^cbr_[A-Za-z0-9_-]{43}$")
TOKEN_ID=re.compile(r"^[a-f0-9]{32}$")
SCRYPT_N=2**15
DUMMY_SALT=bytes(16)

class APIError(Exception):
    def __init__(self,status,code): self.status,self.code=status,code

def username_of(value):
    if not isinstance(value,str): raise APIError(400,"invalid_username")
    value=value.strip().lower()
    if not USERNAME.fullmatch(value): raise APIError(400,"invalid_username")
    return value

def password_of(value):
    if not isinstance(value,str) or not 12<=len(value.encode("utf-8"))<=128:
        raise APIError(400,"password_length_12_to_128_bytes")
    return value

def password_hash(password,salt):
    return hashlib.scrypt(password.encode("utf-8"),salt=salt,n=SCRYPT_N,r=8,p=1,maxmem=64*1024*1024,dklen=32)

def token_hash(token):
    return hashlib.sha256(token.encode("ascii")).digest()

class Store:
    """SQLite file adapter. HTTP handlers only depend on this interface."""
    def __init__(self,path,clock=time.time,ttl=3600,limit=60,window=60):
        self.path=str(Path(path).resolve());self.clock=clock;self.ttl=int(ttl);self.limit=int(limit);self.window=int(window)
        with self.db() as c:
            c.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS accounts(
                id INTEGER PRIMARY KEY,
                username TEXT NOT NULL UNIQUE,
                password_salt BLOB NOT NULL,
                password_digest BLOB NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user','admin','owner')),
                blocked INTEGER NOT NULL DEFAULT 0 CHECK(blocked IN (0,1)),
                model_limit INTEGER CHECK(model_limit IS NULL OR model_limit BETWEEN 1 AND 600),
                unlimited INTEGER NOT NULL DEFAULT 0 CHECK(unlimited IN (0,1)) CHECK(unlimited=0 OR role='owner'),
                created_at INTEGER NOT NULL
            );
            CREATE UNIQUE INDEX IF NOT EXISTS single_owner ON accounts(role) WHERE role='owner';
            CREATE TABLE IF NOT EXISTS audit_events(
                id INTEGER PRIMARY KEY, created_at INTEGER NOT NULL,
                actor_id INTEGER NOT NULL REFERENCES accounts(id), target_id INTEGER NOT NULL REFERENCES accounts(id),
                action TEXT NOT NULL, detail TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS tokens(
                id TEXT PRIMARY KEY,
                account_id INTEGER NOT NULL REFERENCES accounts(id),
                digest BLOB NOT NULL UNIQUE,
                created_at INTEGER NOT NULL,
                expires_at INTEGER NOT NULL,
                revoked_at INTEGER
            );
            CREATE INDEX IF NOT EXISTS token_owner ON tokens(account_id);
            CREATE TABLE IF NOT EXISTS rate_buckets(
                scope TEXT NOT NULL, principal TEXT NOT NULL,
                window_id INTEGER NOT NULL, count INTEGER NOT NULL,
                PRIMARY KEY(scope,principal)
            );
            """)
        if os.name!="nt": os.chmod(self.path,0o600)
    @contextlib.contextmanager
    def db(self):
        c=sqlite3.connect(self.path,timeout=10)
        c.row_factory=sqlite3.Row
        c.execute("PRAGMA foreign_keys=ON")
        try:
            yield c
            c.commit()
        except BaseException:
            c.rollback();raise
        finally:c.close()
    def now(self):return int(self.clock())
    def consume(self,c,scope,principal,limit,seconds):
        """Must be called under BEGIN IMMEDIATE; tokens for same account share one bucket."""
        win=self.now()//seconds
        old=c.execute("SELECT window_id,count FROM rate_buckets WHERE scope=? AND principal=?",(scope,principal)).fetchone()
        count=old["count"] if old and old["window_id"]==win else 0
        if limit is not None and count>=limit:raise APIError(429,"rate_limited")
        c.execute("INSERT INTO rate_buckets(scope,principal,window_id,count) VALUES(?,?,?,?) ON CONFLICT(scope,principal) DO UPDATE SET window_id=excluded.window_id,count=excluded.count",(scope,principal,win,count+1))
    def auth_budget(self,scope,source):
        # Prototype is loopback-only: use socket address, never trust forwarded headers.
        limits={'register':(40,10),'login':(120,30)}
        global_limit,source_limit=limits[scope]
        with self.db() as c:
            c.execute('BEGIN IMMEDIATE')
            self.consume(c,scope+'_global','all',global_limit,60)
            self.consume(c,scope+'_source',source,source_limit,60)
    def create_account(self,username,password,role="user"):
        username=username_of(username);password=password_of(password)
        if role not in ("user","admin","owner"):raise APIError(400,"invalid_role")
        salt=secrets.token_bytes(16);digest=password_hash(password,salt)
        try:
            with self.db() as c:
                cur=c.execute("INSERT INTO accounts(username,password_salt,password_digest,role,created_at) VALUES(?,?,?,?,?)",(username,salt,digest,role,self.now()))
                return {"id":cur.lastrowid,"username":username}
        except sqlite3.IntegrityError:raise APIError(409,"account_unavailable")
    def login(self,username,password):
        # Rate-limiting consumes before password hashing; bucket also charged for failed logins.
        username=username_of(username)
        if not isinstance(password,str) or len(password.encode("utf-8"))>128:raise APIError(401,"invalid_credentials")
        with self.db() as c:
            c.execute("BEGIN IMMEDIATE")
            self.consume(c,"login",username,8,60)
        with self.db() as c:
            row=c.execute("SELECT * FROM accounts WHERE username=?",(username,)).fetchone()
        salt=row["password_salt"] if row else DUMMY_SALT
        digest=password_hash(password,salt)
        match=hmac.compare_digest(digest,row["password_digest"] if row else bytes(32))
        if not row or not match or row["blocked"]:raise APIError(401,"invalid_credentials")
        now=self.now();secret="cbr_"+secrets.token_urlsafe(32);tid=secrets.token_hex(16)
        with self.db() as c:
            c.execute("BEGIN IMMEDIATE")
            fresh=c.execute("SELECT blocked FROM accounts WHERE id=?",(row["id"],)).fetchone()
            if not fresh or fresh["blocked"]:raise APIError(401,"invalid_credentials")
            c.execute("INSERT INTO tokens(id,account_id,digest,created_at,expires_at) VALUES(?,?,?,?,?)",(tid,row["id"],token_hash(secret),now,now+self.ttl))
        # Secret is returned only once, never persisted or logged.
        return {"token":secret,"token_id":tid,"token_type":"Bearer","expires_at":now+self.ttl}
    def authenticate(self,secret,charge=False):
        if not isinstance(secret,str) or not TOKEN.fullmatch(secret):raise APIError(401,"invalid_token")
        with self.db() as c:
            c.execute("BEGIN IMMEDIATE")
            row=c.execute("SELECT a.id AS account_id,a.username,a.role,a.blocked,a.model_limit,a.unlimited,t.id AS token_id,t.expires_at,t.revoked_at FROM tokens t JOIN accounts a ON t.account_id=a.id WHERE t.digest=?",(token_hash(secret),)).fetchone()
            if not row or row["blocked"] or row["revoked_at"] is not None or row["expires_at"]<=self.now():raise APIError(401,"invalid_token")
            if charge:
                limit=None if row["role"]=="owner" and row["unlimited"] else (row["model_limit"] or self.limit)
                self.consume(c,"model",str(row["account_id"]),limit,self.window)
            return {"account_id":row["account_id"],"username":row["username"],"role":row["role"],"token_id":row["token_id"]}
    def check_principal(self,c,principal):
        # Revalidate inside the same transaction as the sensitive read or write.
        row=c.execute('SELECT a.id AS account_id,a.role,a.blocked,t.expires_at,t.revoked_at FROM tokens t JOIN accounts a ON t.account_id=a.id WHERE t.id=? AND a.id=?',(principal['token_id'],principal['account_id'])).fetchone()
        if not row or row['blocked'] or row['revoked_at'] is not None or row['expires_at']<=self.now():raise APIError(401,'invalid_token')
        return row
    def tokens(self,principal):
        with self.db() as c:
            c.execute('BEGIN');self.check_principal(c,principal)
            return [dict(row) for row in c.execute("SELECT id,created_at,expires_at,revoked_at FROM tokens WHERE account_id=? ORDER BY created_at,id",(principal["account_id"],))]
    def revoke(self,principal,token_id):
        if not isinstance(token_id,str) or not TOKEN_ID.fullmatch(token_id):raise APIError(400,"invalid_token_id")
        with self.db() as c:
            c.execute("BEGIN IMMEDIATE");self.check_principal(c,principal)
            cur=c.execute("UPDATE tokens SET revoked_at=? WHERE id=? AND account_id=? AND revoked_at IS NULL",(self.now(),token_id,principal["account_id"]))
            if cur.rowcount!=1:raise APIError(404,"token_not_found")
        return {"revoked":True}
    def block(self,principal,username):
        username=username_of(username)
        with self.db() as c:
            c.execute("BEGIN IMMEDIATE")
            actor=self.check_principal(c,principal)
            if actor["role"] not in ("admin","owner"):raise APIError(403,"admin_required")
            row=c.execute("SELECT id,role FROM accounts WHERE username=?",(username,)).fetchone()
            if not row:raise APIError(404,"account_not_found")
            if row["role"]!="user":raise APIError(403,"cannot_block_administrator")
            c.execute("UPDATE accounts SET blocked=1 WHERE id=?",(row["id"],))
            cur=c.execute("UPDATE tokens SET revoked_at=? WHERE account_id=? AND revoked_at IS NULL",(self.now(),row["id"]))
            self.audit_event(c,principal["account_id"],row["id"],"account_blocked","revoked_tokens="+str(cur.rowcount))
            return {"blocked":True,"revoked_tokens":cur.rowcount}

    def audit_event(self,c,actor_id,target_id,action,detail):
        c.execute("INSERT INTO audit_events(created_at,actor_id,target_id,action,detail) VALUES(?,?,?,?,?)",(self.now(),actor_id,target_id,action,detail))
    def limits(self,principal):
        with self.db() as c:
            c.execute("BEGIN");self.check_principal(c,principal)
            row=c.execute("SELECT id,role,blocked,model_limit,unlimited FROM accounts WHERE id=?",(principal["account_id"],)).fetchone()
            if not row or row["blocked"]:raise APIError(401,"invalid_token")
            unlimited=bool(row["role"]=="owner" and row["unlimited"]);limit=None if unlimited else (row["model_limit"] or self.limit)
            b=c.execute("SELECT window_id,count FROM rate_buckets WHERE scope='model' AND principal=?",(str(row["id"]),)).fetchone()
            used=b["count"] if b and b["window_id"]==self.now()//self.window else 0
            return {"unlimited":unlimited,"limit":limit,"window_seconds":self.window,"used":used,"remaining":None if unlimited else max(0,limit-used)}
    def set_self_unlimited(self,principal,value):
        if type(value) is not bool:raise APIError(400,"invalid_unlimited")
        with self.db() as c:
            c.execute("BEGIN IMMEDIATE")
            actor=self.check_principal(c,principal)
            if actor["role"]!="owner":raise APIError(403,"owner_required")
            cur=c.execute("UPDATE accounts SET unlimited=? WHERE id=? AND role='owner' AND blocked=0",(int(value),principal["account_id"]))
            if cur.rowcount!=1:raise APIError(403,"owner_required")
            self.audit_event(c,principal["account_id"],principal["account_id"],"owner_limit_changed","unlimited="+str(value).lower())
        return self.limits(principal)
    def set_account_limit(self,principal,username,limit):
        if type(limit) is not int or not 1<=limit<=600:raise APIError(400,"invalid_limit")
        username=username_of(username)
        with self.db() as c:
            c.execute("BEGIN IMMEDIATE")
            actor=self.check_principal(c,principal)
            if actor["role"] not in ("admin","owner"):raise APIError(403,"admin_required")
            row=c.execute("SELECT id,role FROM accounts WHERE username=?",(username,)).fetchone()
            if not row:raise APIError(404,"account_not_found")
            if row["role"]!="user":raise APIError(403,"cannot_manage_privileged_limit")
            c.execute("UPDATE accounts SET model_limit=? WHERE id=?",(limit,row["id"]))
            self.audit_event(c,principal["account_id"],row["id"],"account_limit_changed","limit="+str(limit))
        return {"username":username,"limit":limit,"unlimited":False}
    def audit(self,principal):
        with self.db() as c:
            c.execute("BEGIN");actor=self.check_principal(c,principal)
            if actor["role"] not in ("admin","owner"):raise APIError(403,"admin_required")
            return [dict(row) for row in c.execute("SELECT created_at,actor_id,target_id,action,detail FROM audit_events ORDER BY id DESC LIMIT 100")]

def make_handler(store,test_registration=False,gateway=None):
    class Handler(BaseHTTPRequestHandler):
        server_version="CerebraAuthPrototype";sys_version=""
        def log_message(self,*args):pass # No request path, parameters, headers, body or credentials in logs.
        def send_bytes(self,status,ctype,body,headers=None):
            self.send_response(status);self.send_header("Content-Type",ctype);self.send_header("Content-Length",str(len(body)));self.send_header("Cache-Control","no-store");self.send_header("Pragma","no-cache");self.send_header("X-Content-Type-Options","nosniff")
            for k,v in (headers or {}).items():self.send_header(k,v)
            self.end_headers();self.wfile.write(body)
        def send_json(self,status,payload):
            body=json.dumps(payload,ensure_ascii=False,separators=(",",":")).encode();self.send_bytes(status,"application/json; charset=utf-8",body)
        def body(self,keys,max_bytes=32768):
            if self.headers.get("Transfer-Encoding"):raise APIError(400,"transfer_encoding_unsupported")
            if self.headers.get_content_type()!="application/json":raise APIError(415,"json_required")
            try:n=int(self.headers.get("Content-Length",""))
            except ValueError:raise APIError(411,"length_required")
            if n<1 or n>max_bytes:raise APIError(413,"request_size_invalid")
            try:obj=json.loads(self.rfile.read(n).decode("utf-8"))
            except (UnicodeError,json.JSONDecodeError):raise APIError(400,"invalid_json")
            if not isinstance(obj,dict) or (keys is not None and set(obj)!=set(keys)):raise APIError(400,"invalid_fields")
            return obj
        def bearer(self):
            header=self.headers.get("Authorization","");parts=header.split(" ",1)
            if len(parts)!=2 or parts[0].lower()!="bearer":raise APIError(401,"invalid_token")
            return parts[1]
        def principal(self,charge=False):return store.authenticate(self.bearer(),charge)
        def do_GET(self):self.route("GET")
        def do_POST(self):self.route("POST")
        def route(self,method):
            try:
                url=urlsplit(self.path)
                if url.query or url.fragment:raise APIError(400,"query_not_supported")
                path=url.path
                if method=="GET" and path=="/health":return self.send_json(200,{"status":"ok","mode":"local_gateway_configured" if gateway else "local_auth_prototype_only","model_inference":False,"upstream_configured":sorted(gateway.endpoints) if gateway else []})
                if method=="POST" and path=="/auth/register":
                    if not test_registration:raise APIError(403,"registration_disabled")
                    body=self.body(("username","password"));store.auth_budget("register",self.client_address[0]);return self.send_json(201,store.create_account(body["username"],body["password"]))
                if method=="POST" and path=="/auth/login":
                    body=self.body(("username","password"));store.auth_budget("login",self.client_address[0]);return self.send_json(200,store.login(body["username"],body["password"]))
                if method=="GET" and path=="/auth/me":
                    p=self.principal();return self.send_json(200,{k:p[k] for k in ("account_id","username","role")})
                if method=="GET" and path=="/auth/limits":return self.send_json(200,store.limits(self.principal()))
                if method=="POST" and path=="/owner/limits/self":
                    b=self.body(("unlimited",));p=self.principal();return self.send_json(200,store.set_self_unlimited(p,b["unlimited"]))
                if method=="POST" and path=="/admin/accounts/limits":
                    b=self.body(("username","limit"));p=self.principal();return self.send_json(200,store.set_account_limit(p,b["username"],b["limit"]))
                if method=="GET" and path=="/admin/audit":return self.send_json(200,{"events":store.audit(self.principal())})
                if method=="GET" and path=="/auth/tokens":
                    return self.send_json(200,{"tokens":store.tokens(self.principal())})
                if method=="POST" and path=="/auth/tokens/revoke":
                    b=self.body(("token_id",));p=self.principal();return self.send_json(200,store.revoke(p,b["token_id"]))
                if method=="POST" and path=="/admin/accounts/block":
                    b=self.body(("username",));p=self.principal();return self.send_json(200,store.block(p,b["username"]))
                if method=="POST" and path in ("/v1/chat","/v1/chat/completions","/v1/images/generate","/generate"):
                    if gateway is not None:
                        # Early auth rejects invalid credentials without charging. Validate body before reserve.
                        secret=self.bearer();store.authenticate(secret,False)
                        body=self.body(None,16384 if path in ("/v1/chat","/v1/chat/completions") else 2048)
                        prepared=gateway.validate(path,body,secret)
                        # Recheck + charge atomically exactly once before one dispatch attempt, no retry/refund.
                        ctype,raw,headers=gateway.forward(prepared,secret,charge=lambda:store.authenticate(secret,True))
                        return self.send_bytes(200,ctype,raw,headers)
                    p=self.principal(charge=True)
                    # Auth gate only. No inference, no forwarding, no real model access/token.
                    return self.send_json(200,{"authorized":True,"model_inference":False,"mode":"local_auth_prototype_only","route":path})
                raise APIError(404,"not_found")
            except APIError as exc:self.send_json(exc.status,{"error":exc.code})
            except (BrokenPipeError,ConnectionResetError,TimeoutError):pass
            except Exception:
                # Do not log exceptions that might contain user input or secrets.
                self.send_json(500,{"error":"internal_error"})
    return Handler

class BoundedHTTPServer(ThreadingHTTPServer):
    # Local prototype: bounded worker count and socket read/write timeout.
    def __init__(self,*args,**kwargs):
        self.slots=threading.BoundedSemaphore(16)
        super().__init__(*args,**kwargs)
    def get_request(self):
        request,address=super().get_request();request.settimeout(5);return request,address
    def process_request(self,request,address):
        if not self.slots.acquire(False):
            try:request.sendall(b'HTTP/1.0 503 Service Unavailable\\r\\nContent-Length: 0\\r\\nConnection: close\\r\\n\\r\\n')
            except OSError:pass
            finally:self.shutdown_request(request)
            return
        try:super().process_request(request,address)
        except BaseException:self.slots.release();raise
    def process_request_thread(self,request,address):
        try:super().process_request_thread(request,address)
        finally:self.slots.release()

def main():
    parser=argparse.ArgumentParser(description="Loopback-only Cerebra test account service")
    dbgroup=parser.add_mutually_exclusive_group(required=True);dbgroup.add_argument("--db");dbgroup.add_argument("--postgres",action="store_true");parser.add_argument("--allow-local-postgres-test",action="store_true");parser.add_argument("--production",action="store_true");parser.add_argument("--port",default=8765,type=int);parser.add_argument("--ttl",default=3600,type=int);parser.add_argument("--rate-limit",default=60,type=int);parser.add_argument("--rate-window",default=60,type=int)
    parser.add_argument("--enable-model-gateway",action="store_true");parser.add_argument("--allow-test-registration",action="store_true");provision=parser.add_mutually_exclusive_group();provision.add_argument("--create-test-admin",metavar="USERNAME");provision.add_argument("--create-test-owner",metavar="USERNAME")
    args=parser.parse_args()
    if min(args.ttl,args.rate_limit,args.rate_window)<1:parser.error("Positive TTL and rate limits required")
    os.umask(0o077)
    if args.production:
        if not args.postgres or not os.environ.get("CEREBRA_DATABASE_URL"):
            parser.error("Production requires durable PostgreSQL; SQLite or missing database forbidden")
        parser.error("External production serving disabled pending real PostgreSQL and HTTPS review")
    if args.postgres:
        try:
            from postgres_store import PostgresStore
            store=PostgresStore(os.environ.get("CEREBRA_DATABASE_URL"),allow_local_test=args.allow_local_postgres_test,ttl=args.ttl,limit=args.rate_limit,window=args.rate_window)
        except Exception:parser.error("Durable database unavailable or invalid; SQLite fallback forbidden")
    else:
        if args.allow_local_postgres_test:parser.error("Local PostgreSQL test flag requires --postgres")
        store=Store(args.db,ttl=args.ttl,limit=args.rate_limit,window=args.rate_window)
    if args.create_test_admin or args.create_test_owner:
        # Explicit terminal-only provisioning. No default privileged credentials.
        role="owner" if args.create_test_owner else "admin";username=args.create_test_owner or args.create_test_admin
        pw=getpass.getpass("Test privileged account password: ");store.create_account(username,pw,role);print("Test privileged account created",flush=True);return
    gateway=None
    if args.enable_model_gateway:
        from model_gateway import Gateway
        try:gateway=Gateway.from_env()
        except ValueError:parser.error("Invalid model gateway configuration; no service started")
    server=BoundedHTTPServer(("127.0.0.1",args.port),make_handler(store,args.allow_test_registration,gateway))
    print("READY "+str(server.server_address[1]),flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
if __name__=="__main__":
    # Gateway and HTTP handler must share the same exception class in CLI use.
    sys.modules.setdefault("auth_server",sys.modules[__name__])
    main()

