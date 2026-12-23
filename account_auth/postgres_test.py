"""Run only on fresh dedicated loopback test DB; never Neon or production. Requires real PostgreSQL."""
import concurrent.futures, hashlib, json, os, secrets, subprocess, sys, urllib.error, urllib.request
from pathlib import Path
from psycopg.conninfo import conninfo_to_dict
from auth_server import APIError
from postgres_store import PostgresStore
ROOT=Path(__file__).parent
checks=[]
def check(name,condition):
    assert condition,name
    checks.append(name);print('PASS',name,flush=True)
def denial(call,status):
    try:call();return False
    except APIError as e:return e.status==status

def main():
    dsn=os.environ.get('CEREBRA_PG_TEST_URL','');cfg=conninfo_to_dict(dsn)
    if cfg.get('host') not in ('127.0.0.1','localhost','::1') or not cfg.get('dbname','').startswith('cerebra_test_'):
        raise SystemExit('Dedicated fresh loopback cerebra_test_* database required')
    a=PostgresStore(dsn,allow_local_test=True,limit=3,window=3600)
    with a.db() as c:
        if c.execute('SELECT COUNT(*) AS n FROM accounts').fetchone()['n']:raise SystemExit('Database not empty; create a fresh test database')
    pw=secrets.token_urlsafe(24)
    a.create_account('test-owner',pw,'owner');a.create_account('test-user',pw)
    check('owner unique',denial(lambda:a.create_account('other-owner',pw,'owner'),409))
    owner=a.login('test-owner',pw);usr=a.login('test-user',pw);usr2=a.login('test-user',pw)
    op=a.authenticate(owner['token']);p=a.authenticate(usr['token']);a.set_self_unlimited(op,True)
    check('only owner unlimited',a.limits(op)['unlimited'] and denial(lambda:a.set_self_unlimited(p,True),403))
    # Separate independent Store instances represent separate service processes' transactions.
    b=PostgresStore(dsn,allow_local_test=True,limit=3,window=3600)
    def charge(i):
        try:(a if i%2 else b).authenticate((usr if i%2 else usr2)['token'],True);return 200
        except APIError as ex:return ex.status
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:statuses=list(pool.map(charge,range(12)))
    check('shared concurrency quota 3/12 charged, 9 denied',statuses.count(200)==3 and statuses.count(429)==9 and b.limits(p)['used']==3)
    stale=a.authenticate(owner['token']);oe=b.login('test-owner',pw);valid=b.authenticate(oe['token']);b.revoke(valid,owner['token_id'])
    check('revoked prior principal cannot mutate',denial(lambda:a.set_self_unlimited(stale,False),401) and b.limits(valid)['unlimited'])
    check('revoked principal cannot block',denial(lambda:a.block(stale,'test-user'),401))
    audit=b.audit(valid);check('audit records only verified mutations',len(audit)==1 and audit[0]['action']=='owner_limit_changed')
    b.block(valid,'test-user');check('ban invalidates both tokens',denial(lambda:a.authenticate(usr['token']),401) and denial(lambda:b.authenticate(usr2['token']),401))
    with b.db() as c:
        row=c.execute('SELECT password_salt,password_digest FROM accounts WHERE username=?',('test-owner',)).fetchone();tok=c.execute('SELECT digest FROM tokens WHERE id=?',(oe['token_id'],)).fetchone()
        check('salt and scrypt digest stored; token hash only',len(row['password_salt'])==16 and len(row['password_digest'])==32 and tok['digest']==hashlib.sha256(oe['token'].encode()).digest())
    # Start/restart actual HTTP CLI twice with same DB; no credentials on command line.
    env={**os.environ,'CEREBRA_DATABASE_URL':dsn}
    for _ in range(2):
        s=subprocess.Popen([sys.executable,str(ROOT/'auth_server.py'),'--postgres','--allow-local-postgres-test','--port','0'],env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        try:
            line=s.stdout.readline();assert line.startswith('READY '),'gateway start failed';port=int(line.split()[1]);url=f'http://127.0.0.1:{port}'
            q=urllib.request.Request(url+'/auth/me',headers={'Authorization':'Bearer '+oe['token']})
            with urllib.request.urlopen(q,timeout=10) as r:assert json.load(r)['role']=='owner'
            q=urllib.request.Request(url+'/auth/limits',headers={'Authorization':'Bearer '+oe['token']})
            with urllib.request.urlopen(q,timeout=10) as r:assert json.load(r)['unlimited'] is True
        finally:
            s.terminate();s.communicate(timeout=10)
    check('actual process restart preserves owner and session',True)
    print('TOTAL',len(checks),'/',len(checks))
if __name__=='__main__':main()
