"""Explicit Render pilot: durable PostgreSQL accounts only, optional verified own gateway."""
import argparse, hmac, os, re, sys, threading
from urllib.parse import parse_qs,urlsplit
from auth_server import APIError,BoundedHTTPServer,make_handler,username_of,password_of
from postgres_store import PostgresStore
from model_gateway import Gateway
OWNER='elif'
HOST=re.compile(r'^[a-z0-9][a-z0-9-]{0,62}\.onrender\.com$')
SETUP_SECRET=re.compile(r'^[A-Za-z0-9_-]{32,128}$')
FORM='''<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Cerebra AI | Elif</title></head><body><main><h1>Cerebra AI: настройка владельца</h1><p>Имя владельца: Elif. Код активации возьмите из своего закрытого Render Dashboard. Не отправляйте его в чат.</p><form method="post" action="/owner/setup"><p><label>Одноразовый код <input name="activation" type="password" required minlength="32" maxlength="128" autocomplete="off"></label></p><p><label>Пароль владельца <input name="password" type="password" required minlength="12" maxlength="128" autocomplete="new-password"></label></p><button type="submit">Создать владельца</button></form></main></body></html>'''.encode('utf-8')
DONE='''<!doctype html><html lang="ru"><head><meta charset="utf-8"><title>Cerebra AI</title></head><body><h1>Владелец создан</h1><p>Теперь войдите в Cerebra AI с именем Elif и выбранным паролем. Удалите код активации из Render Dashboard.</p></body></html>'''.encode()
OFF='''<!doctype html><html lang="ru"><head><meta charset="utf-8"><title>Cerebra AI</title></head><body><h1>Настройка владельца закрыта</h1></body></html>'''.encode()
SEC_HEADERS={'Strict-Transport-Security':'max-age=31536000','Content-Security-Policy':"default-src 'none'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'",'X-Frame-Options':'DENY','Referrer-Policy':'no-referrer','Permissions-Policy':'camera=(), microphone=(), geolocation=()'}
MODEL_ROUTES={'/v1/chat','/v1/chat/completions','/v1/images/generate','/generate'}
def config(env):
    if env.get('CEREBRA_PILOT')!='1' or env.get('RENDER')!='true':raise ValueError('Explicit Render pilot configuration required')
    base=env.get('CEREBRA_PUBLIC_BASE_URL','');p=urlsplit(base)
    if p.scheme!='https' or not HOST.fullmatch(p.hostname or '') or base!='https://'+p.hostname or env.get('RENDER_EXTERNAL_HOSTNAME')!=p.hostname:
        raise ValueError('Exact Render HTTPS hostname required')
    if not env.get('CEREBRA_DATABASE_URL'):raise ValueError('Durable PostgreSQL required')
    if env.get('CEREBRA_GATEWAY_TEST_STUB')=='1':raise ValueError('Test stub forbidden on public pilot')
    secret=env.get('CEREBRA_OWNER_ACTIVATION','')
    if secret and not SETUP_SECRET.fullmatch(secret):raise ValueError('Invalid activation secret format')
    port=int(env.get('PORT','10000'))
    if not 1<=port<=65535:raise ValueError('Invalid port')
    return base,p.hostname,port,secret

def owner_available(store):
    with store.db() as c:return c.execute("SELECT id FROM accounts WHERE role='owner' OR username=?",(OWNER,)).fetchone() is None

def pilot_handler(store,base,host,activation,gateway=None,registration=True):
    Parent=make_handler(store,registration,gateway)
    class Handler(Parent):
        def log_error(self,*a):pass
        def send_bytes(self,status,ctype,body,headers=None):
            super().send_bytes(status,ctype,body,{**(headers or {}),**SEC_HEADERS})
        def do_GET(self):self.route('GET')
        def do_POST(self):self.route('POST')
        def route(self,method):
            try:
                url=urlsplit(self.path);path=url.path
                if url.query or url.fragment:raise APIError(400,'query_not_supported')
                # Platform readiness probe: no data, no credentials, no DB wake per probe.
                if method=='GET' and path=='/health':return self.send_json(200,{'status':'ok','mode':'render_accounts_pilot','database':'postgresql','registration_enabled':registration,'model_inference':False,'upstream_configured':sorted(gateway.endpoints) if gateway else []})
                # Render edge terminates TLS. Only exact public host + verified proxy HTTPS indication.
                # Never use forwarded client-IP as a trusted identity; conservative source/global budgets.
                if self.headers.get_all('Host')!=[host] or self.headers.get_all('X-Forwarded-Proto')!=['https']:
                    raise APIError(403,'https_required')
                if method=='GET' and path=='/owner/setup':
                    enabled=bool(activation and owner_available(store))
                    return self.send_bytes(200 if enabled else 404,'text/html; charset=utf-8',FORM if enabled else OFF)
                if method=='POST' and path=='/owner/setup':
                    store.auth_budget('register',self.client_address[0])
                    if not activation or not owner_available(store):return self.send_bytes(404,'text/html; charset=utf-8',OFF)
                    if self.headers.get_all('Origin')!=[base] or self.headers.get('Transfer-Encoding') or self.headers.get_content_type()!='application/x-www-form-urlencoded':raise APIError(403,'setup_origin_required')
                    try:n=int(self.headers.get('Content-Length',''))
                    except ValueError:raise APIError(400,'invalid_setup')
                    if not 1<=n<=2048:raise APIError(400,'invalid_setup')
                    try:parts=parse_qs(self.rfile.read(n).decode('utf-8'),max_num_fields=2,strict_parsing=True,keep_blank_values=True)
                    except (ValueError,UnicodeError):raise APIError(400,'invalid_setup')
                    if set(parts)!={'activation','password'} or any(len(v)!=1 for v in parts.values()):raise APIError(400,'invalid_setup')
                    supplied=parts['activation'][0]
                    if not SETUP_SECRET.fullmatch(supplied) or not hmac.compare_digest(supplied,activation):raise APIError(403,'invalid_activation')
                    # DB unique owner/username constraint makes concurrent activations single-use.
                    store.create_account(OWNER,password_of(parts['password'][0]),'owner')
                    return self.send_bytes(201,'text/html; charset=utf-8',DONE)
                if method=='POST' and path=='/auth/register':
                    if not registration:raise APIError(403,'registration_disabled')
                    body=self.body(('username','password'));store.auth_budget('register',self.client_address[0])
                    if username_of(body['username'])==OWNER:raise APIError(409,'account_unavailable')
                    return self.send_json(201,store.create_account(body['username'],body['password']))
                if method=='POST' and path in MODEL_ROUTES and gateway is None:
                    store.authenticate(self.bearer(),False);raise APIError(503,'model_not_configured')
                return super().route(method)
            except APIError as exc:self.send_json(exc.status,{'error':exc.code})
            except (BrokenPipeError,ConnectionResetError,TimeoutError):pass
            except Exception:self.send_json(500,{'error':'internal_error'})
    return Handler

def main():
    p=argparse.ArgumentParser(description='Explicit Render PostgreSQL account pilot');p.add_argument('--staging',action='store_true',required=True);a=p.parse_args()
    try:
        base,host,port,activation=config(os.environ)
        store=PostgresStore(os.environ['CEREBRA_DATABASE_URL'],ttl=3600,limit=60,window=60,initialize_schema=False,require_limited_role=True)
        has_gateway=any(os.environ.get('CEREBRA_'+model+'_UPSTREAM_'+k) for model in ('LUMINA','URIA') for k in ('URL','TOKEN','REVISION'))
        gateway=Gateway.from_env() if has_gateway else None
        registration=os.environ.get('CEREBRA_REGISTRATION_ENABLED','0')=='1'
    except Exception:p.error('Render pilot configuration invalid or database unavailable; no fallback/service started')
    server=BoundedHTTPServer(('0.0.0.0',port),pilot_handler(store,base,host,activation,gateway,registration))
    server.slots=threading.BoundedSemaphore(6) # scrypt uses ~32 MiB/worker; keep free plan RAM bounded
    print('READY Render PostgreSQL account pilot',flush=True)
    try:server.serve_forever()
    finally:server.server_close()
if __name__=='__main__':main()
