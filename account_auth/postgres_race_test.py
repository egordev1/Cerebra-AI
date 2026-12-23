"""Deterministic real loopback Postgres HTTP interleaving tests, dedicated fresh DBs."""
import json,os,secrets,socket,tempfile,threading,time
from urllib.parse import urlsplit,urlunsplit
from psycopg.conninfo import conninfo_to_dict
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import urllib.request,urllib.error
from auth_server import BoundedHTTPServer,make_handler
from postgres_store import PostgresStore as Store
BASE=Path(__file__).parent
checks=[]
def verify(name,value):
 assert value,name
 checks.append(name);print("PASS",name)
class RaceStore(Store):
 def __init__(self,*a,**kw):
  super().__init__(*a,allow_local_test=True,**kw)
  self.pause=None;self.arrived=threading.Event();self.proceed=threading.Event()
 def barrier(self,name):
  if self.pause==name:
   self.arrived.set()
   if not self.proceed.wait(10):raise RuntimeError('test barrier timed out')
 def set_account_limit(self,p,u,l):self.barrier('limit');return super().set_account_limit(p,u,l)
 def set_self_unlimited(self,p,v):self.barrier('owner');return super().set_self_unlimited(p,v)
 def block(self,p,u):self.barrier('block');return super().block(p,u)
@contextmanager
def serve(store):
 server=BoundedHTTPServer(('127.0.0.1',0),make_handler(store,True));thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
 host,port=server.server_address
 def req(method,path,body=None,token=None,extra=None):
  data=json.dumps(body).encode() if body is not None else (b'{}' if method=='POST' else None);headers={'Content-Type':'application/json'} if data is not None else {}
  if token:headers['Authorization']='Bearer '+token
  headers.update(extra or {})
  rq=urllib.request.Request(f'http://{host}:{port}'+path,data=data,headers=headers,method=method)
  try:
   with urllib.request.urlopen(rq,timeout=10) as r:return r.status,json.loads(r.read())
  except urllib.error.HTTPError as e:return e.code,json.loads(e.read())
 try:yield req,(host,port)
 finally:server.shutdown();server.server_close();thread.join(2)
def token(req,user,pw):
 s,r=req('POST','/auth/login',{'username':user,'password':pw});assert s==200
 return r
def race(store,req,name,path,body,stale,valid):
 store.pause=name;store.arrived.clear();store.proceed.clear()
 with ThreadPoolExecutor(max_workers=1) as pool:
  future=pool.submit(req,'POST',path,body,stale['token'])
  try:
   assert store.arrived.wait(5),'request did not reach mutation barrier'
   # The first request already passed HTTP authenticate but has not started the mutation transaction.
   assert req('POST','/auth/tokens/revoke',{'token_id':stale['token_id']},valid['token'])[0]==200
  finally:store.proceed.set()
  status,res=future.result(timeout=5)
 store.pause=None
 return status,res
def database(suffix):
 dsn=os.environ.get('CEREBRA_PG_TEST_URL','');cfg=conninfo_to_dict(dsn)
 if cfg.get('host') not in ('127.0.0.1','localhost','::1') or not cfg.get('dbname','').startswith('cerebra_test_'):raise SystemExit('dedicated loopback test DB required')
 p=urlsplit(dsn);result=urlunsplit((p.scheme,p.netloc,'/cerebra_test_'+suffix,p.query,p.fragment))
 s=Store(result,allow_local_test=True)
 with s.db() as c:
  if c.execute('SELECT COUNT(*) AS n FROM accounts').fetchone()['n']:raise SystemExit('fresh race DB required')
 return result

def main():
 with tempfile.TemporaryDirectory(prefix='cerebra-race-test-') as tmp:
  pw=secrets.token_urlsafe(24);store=RaceStore(database('races'),limit=3,window=3600)
  for user,role in [('dummy-admin','admin'),('dummy-owner','owner'),('dummy-target','user')]:store.create_account(user,pw,role)
  with serve(store) as (req,_):
   a=token(req,'dummy-admin',pw);a2=token(req,'dummy-admin',pw);o=token(req,'dummy-owner',pw);o2=token(req,'dummy-owner',pw);u=token(req,'dummy-target',pw)
   status,res=race(store,req,'limit','/admin/accounts/limits',{'username':'dummy-target','limit':600},a,a2)
   verify('revoked AFTER authenticate: admin limit mutation denied atomically',status==401 and req('GET','/auth/limits',token=u['token'])[1]['limit']==3)
   status,res=race(store,req,'owner','/owner/limits/self',{'unlimited':True},o,o2)
   verify('revoked AFTER authenticate: owner unlimited mutation denied atomically',status==401 and req('GET','/auth/limits',token=o2['token'])[1]['unlimited'] is False)
   a3=token(req,'dummy-admin',pw);status,res=race(store,req,'block','/admin/accounts/block',{'username':'dummy-target'},a3,a2)
   verify('revoked AFTER authenticate: ban mutation denied atomically',status==401 and req('GET','/auth/me',token=u['token'])[0]==200)
   verify('rejected mutation races create no audit entries',req('GET','/admin/audit',token=a2['token'])[1]['events']==[])
  # Controlled clock to expire precisely after auth, before mutation; no sleeps.
  clock=[1000];exp=RaceStore(database('expiry'),ttl=60,clock=lambda:clock[0])
  exp.create_account('dummy-owner',pw,'owner')
  with serve(exp) as (req,_):
   oo=token(req,'dummy-owner',pw);exp.pause='owner'
   with ThreadPoolExecutor(max_workers=1) as pool:
    f=pool.submit(req,'POST','/owner/limits/self',{'unlimited':True},oo['token'])
    try:assert exp.arrived.wait(5);clock[0]+=61
    finally:exp.proceed.set()
    status,_=f.result(timeout=5)
   with exp.db() as c:state=c.execute('SELECT unlimited FROM accounts').fetchone()['unlimited']
   verify('expired AFTER authenticate: owner mutation denied atomically',status==401 and state==0)
  budget=Store(database('budget'),allow_local_test=True)
  with serve(budget) as (req,(host,port)):
   stat=[req('POST','/auth/register',{'username':'!','password':'invalid'},extra={'X-Forwarded-For':f'203.0.113.{i+1}'})[0] for i in range(11)]
   verify('registration source budget ignores forged forwarded IP',stat[:10]==[400]*10 and stat[-1]==429)
   stat=[req('POST','/auth/login',{'username':'!','password':'invalid'},extra={'X-Forwarded-For':f'203.0.113.{i+1}'})[0] for i in range(31)]
   verify('login source budget ignores forged forwarded IP',stat[:30]==[400]*30 and stat[-1]==429)
   sockets=[]
   try:
    for _ in range(16):
     s=socket.create_connection((host,port),2);s.settimeout(2);s.sendall(b'GET /health HTTP/1.1\r\nHost: local');sockets.append(s)
    time.sleep(.2)
    s=socket.create_connection((host,port),2);s.settimeout(2);s.sendall(b'GET /health HTTP/1.1\r\nHost: local\r\n\r\n');reply=s.recv(512);s.close()
    verify('worker ceiling rejects 17th pending request',b'503 Service Unavailable' in reply)
   finally:
    for s in sockets:s.close()
  # Global budget is deliberately separate from source count.
  glob=Store(database('global'),allow_local_test=True,clock=lambda:1000)
  for i in range(40):glob.auth_budget('register',f'fixture-{i}')
  from auth_server import APIError
  try:glob.auth_budget('register','fixture-41');raise AssertionError('global budget not enforced')
  except APIError as e:verify('global registration budget also enforced',e.status==429)
 Path(BASE/'postgres-race-result.json').write_text(json.dumps({'passed':len(checks),'total':len(checks),'tests':checks,'scope':'controlled real loopback PostgreSQL HTTP interleavings, dummy identities only'},indent=2))
 print('TOTAL',len(checks),'/',len(checks))
if __name__=='__main__':main()

