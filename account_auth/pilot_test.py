"""Pilot integration. Simulated trusted edge headers + real local HTTP; no Render deployment."""
import argparse,contextlib,json,os,re,secrets,tempfile,threading,urllib.request,urllib.error,urllib.parse
from pathlib import Path
from auth_server import Store,BoundedHTTPServer
from postgres_store import PostgresStore
from model_gateway import Gateway,Endpoint,valid_png32
from render_pilot import config,pilot_handler,SetupCSRF,CSRF_TTL
from stub_upstream import StubState,make_server,LUMINA_REV,URIA_REV
BASE='https://cerebra-pilot-fixture.onrender.com';HOST=BASE[8:];checks=[]
def check(name,v):
 assert v,name
 checks.append(name);print('PASS',name,flush=True)
@contextlib.contextmanager
def running(store,activation,gateway=None):
 server=BoundedHTTPServer(('127.0.0.1',0),pilot_handler(store,BASE,HOST,activation,gateway,True));t=threading.Thread(target=server.serve_forever,daemon=True);t.start()
 def req(method,path,body=None,token=None,edge=True,origin=None,form=False,cookie=None,fetch_site=None):
  headers={'Host':HOST,'X-Forwarded-Proto':'https'} if edge else {}
  if token:headers['Authorization']='Bearer '+token
  if origin:headers['Origin']=origin
  if cookie:headers['Cookie']=cookie
  if fetch_site:headers['Sec-Fetch-Site']=fetch_site
  data=None
  if body is not None:
   data=(urllib.parse.urlencode(body) if form else json.dumps(body)).encode();headers['Content-Type']='application/x-www-form-urlencoded' if form else 'application/json'
  q=urllib.request.Request('http://127.0.0.1:'+str(server.server_address[1])+path,data=data,headers=headers,method=method)
  try:
   with urllib.request.urlopen(q,timeout=10) as r:
    raw=r.read();return r.status,json.loads(raw) if r.headers.get_content_type()=='application/json' else raw,r.headers
  except urllib.error.HTTPError as e:
   raw=e.read();return e.code,json.loads(raw) if e.headers.get_content_type()=='application/json' else raw,e.headers
 try:yield req
 finally:server.shutdown();server.server_close();t.join(2)
def main():
 p=argparse.ArgumentParser();p.add_argument('--sqlite-test',action='store_true');a=p.parse_args()
 activation=secrets.token_urlsafe(36);pw=secrets.token_urlsafe(24);lum=secrets.token_urlsafe(36);uria=secrets.token_urlsafe(36)
 sample={'RENDER':'true','CEREBRA_PILOT':'1','RENDER_EXTERNAL_HOSTNAME':HOST,'CEREBRA_PUBLIC_BASE_URL':BASE,'CEREBRA_DATABASE_URL':'fixture_not_connected','CEREBRA_OWNER_ACTIVATION':activation,'PORT':'10000'}
 check('explicit pilot configuration exact HTTPS host',config(sample)[:3]==(BASE,HOST,10000))
 for edit in ({'CEREBRA_PILOT':'0'},{'CEREBRA_DATABASE_URL':''},{'CEREBRA_PUBLIC_BASE_URL':'http://'+HOST},{'RENDER_EXTERNAL_HOSTNAME':'evil.example'},{'CEREBRA_GATEWAY_TEST_STUB':'1'},{'CEREBRA_OWNER_ACTIVATION':'short'}):
  try:config({**sample,**edit});raise AssertionError('unsafe startup config accepted')
  except ValueError:pass
 check('missing DB, fake public host, HTTP and public stub rejected',True)
 clock=[1000];manager=SetupCSRF(activation,lambda:clock[0]);nonce,cookie=manager.issue()
 check('nonce bound to cookie; forged cookie denied',not manager.consume(nonce,secrets.token_urlsafe(32)))
 check('nonce single-use',manager.consume(nonce,cookie) and not manager.consume(nonce,cookie))
 nonce,cookie=manager.issue();clock[0]+=CSRF_TTL;check('nonce expires at TTL',not manager.consume(nonce,cookie))
 with tempfile.TemporaryDirectory() as tmp:
  if a.sqlite_test:store=Store(Path(tmp)/'test.sqlite',limit=3,window=3600)
  else:
   from psycopg.conninfo import conninfo_to_dict
   dsn=os.environ.get('CEREBRA_PG_TEST_URL','');cfg=conninfo_to_dict(dsn)
   if cfg.get('host') not in ('127.0.0.1','localhost','::1') or not cfg.get('dbname','').startswith('cerebra_test_'):raise SystemExit('dedicated fresh loopback Postgres required')
   store=PostgresStore(dsn,allow_local_test=True,limit=3,window=3600,initialize_schema=False,require_limited_role=True)
   with store.db() as c:assert c.execute('SELECT COUNT(*) AS n FROM accounts').fetchone()['n']==0
  with running(store,activation) as req:
   check('health safe for private platform probe',req('GET','/health',edge=False)[1]['mode']=='render_accounts_pilot')
   check('public auth rejects untrusted proxy/HTTP',req('POST','/auth/register',{'username':'dummy','password':pw},edge=False)[0]==403)
   check('Elif reserved case independent before setup',req('POST','/auth/register',{'username':'eLiF','password':pw})[0]==409)
   def form_context():
    s,html,h=req('GET','/owner/setup');assert s==200;nonce=re.search(rb'name="csrf" value="([A-Za-z0-9._-]+)"',html).group(1).decode();cookie=h['Set-Cookie'].split(';')[0]
    return html,h,{'activation':activation,'password':pw,'csrf':nonce},cookie
   html,h,body,cookie=form_context();check('setup form no secret and security headers',activation.encode() not in html and h.get('Strict-Transport-Security') and h.get('X-Frame-Options')=='DENY' and h.get('Referrer-Policy')=='same-origin' and all(x in h['Set-Cookie'] for x in ('Secure','HttpOnly','SameSite=Strict')))
   check('cross origin form rejected with otherwise valid cookie and nonce',req('POST','/owner/setup',body,origin='https://bad.example',form=True,cookie=cookie)[0]==403)
   check('null Origin denied with valid token',req('POST','/owner/setup',body,origin='null',form=True,cookie=cookie)[0]==403)
   check('cross-site Fetch Metadata denied even missing Origin',req('POST','/owner/setup',body,form=True,cookie=cookie,fetch_site='cross-site')[0]==403)
   check('bare missing-Origin POST rejected without cookie',req('POST','/owner/setup',body,form=True)[0]==403)
   check('wrong activation rejected with valid form',req('POST','/owner/setup',{**body,'activation':secrets.token_urlsafe(36)},origin=BASE,form=True,cookie=cookie)[0]==403)
   check('nonce replay rejected before owner exists',req('POST','/owner/setup',body,form=True,cookie=cookie)[0]==403)
   html,h,body,cookie=form_context()
   s,body_out,h=req('POST','/owner/setup',body,form=True,cookie=cookie);check('origin-absent legitimate form creates owner with no secret echo',s==201 and pw.encode() not in body_out and activation.encode() not in body_out)
   check('setup closed afterward, replay rejected',req('GET','/owner/setup')[0]==404 and req('POST','/owner/setup',body,origin=BASE,form=True,cookie=cookie)[0]==404)
   s,r,_=req('POST','/auth/login',{'username':'ELIF','password':pw});assert s==200;owner=r['token']
   check('Elif owner role authenticated',req('GET','/auth/me',token=owner)[1]['role']=='owner')
   check('regular test account created',req('POST','/auth/register',{'username':'pilot-dummy','password':pw})[0]==201)
   s,r,_=req('POST','/auth/login',{'username':'pilot-dummy','password':pw});assert s==200;user=r['token']
   check('regular account cannot disable limit',req('POST','/owner/limits/self',{'unlimited':True},user)[0]==403)
   check('owner can disable own limit',req('POST','/owner/limits/self',{'unlimited':True},owner)[1]['unlimited'])
   check('unconfigured gateway rejects no fake success/charge',req('POST','/v1/chat',{},user)[0]==503 and req('GET','/auth/limits',token=user)[1]['used']==0)
  # Explicit stub only in this test, never reachable by actual Render entrypoint config.
  state=StubState(lum,uria);stub=make_server(state);t=threading.Thread(target=stub.serve_forever,daemon=True);t.start();url='http://127.0.0.1:'+str(stub.server_address[1]);gw=Gateway({'lumina':Endpoint(url,lum,LUMINA_REV),'uria':Endpoint(url,uria,URIA_REV)},timeout=2)
  try:
   with running(store,'',gw) as req:
    check('owner persists and setup remains closed after service restart',req('GET','/auth/me',token=owner)[1]['role']=='owner' and req('GET','/owner/setup')[0]==404)
    pl={'model':'lumina','messages':[{'role':'user','content':'test'}],'max_tokens':8};pu={'model':'uria','prompt':'синий круг слева','seed':2}
    s,r,_=req('POST','/v1/chat',pl,user);check('actual gateway+durable DB text fixture',s==200 and r['revision']==LUMINA_REV and state.counts['lumina']==1)
    s,r,h=req('POST','/v1/images/generate',pu,user);check('actual gateway+durable DB PNG fixture',s==200 and valid_png32(r) and h['X-Uria-Revision']==URIA_REV and state.counts['uria']==1)
    check('both model routes share same durable quota',req('GET','/auth/limits',token=user)[1]['used']==2 and req('POST','/v1/chat',pl,user)[0]==200 and req('POST','/v1/images/generate',pu,user)[0]==429)
    check('owner block denies model gateway before dispatch',req('POST','/admin/accounts/block',{'username':'pilot-dummy'},owner)[0]==200 and req('POST','/v1/chat',pl,user)[0]==401 and state.counts=={'lumina':2,'uria':1})
  finally:stub.shutdown();stub.server_close();t.join(2)
 print('TOTAL',len(checks),'/',len(checks))
if __name__=='__main__':main()
