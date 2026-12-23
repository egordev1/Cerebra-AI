"""Actual local gateway subprocess + controlled stub upstream tests, no model inference."""
import contextlib,hashlib,json,os,secrets,subprocess,sys,tempfile,threading,urllib.request,urllib.error
from pathlib import Path
from auth_server import Store
from model_gateway import Gateway,valid_png32
from stub_upstream import StubState,make_server,LUMINA_REV,URIA_REV
BASE=Path(__file__).parent
checks=[]
def verify(name,value):
    assert value,name
    checks.append(name);print("PASS",name,flush=True)
@contextlib.contextmanager
def run_gateway(db,env):
    args=[sys.executable,str(BASE/"auth_server.py"),"--db",str(db),"--port","0","--allow-test-registration","--enable-model-gateway","--rate-limit","60","--rate-window","3600"]
    proc=subprocess.Popen(args,env={**os.environ,**env},stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    try:
        line=proc.stdout.readline().strip();assert line.startswith("READY "),line
        port=int(line.split()[1])
        def request(method,path,body=None,token=None):
            data=json.dumps(body,ensure_ascii=False).encode() if body is not None else (b"{}" if method=="POST" else None)
            headers={"Content-Type":"application/json"} if data is not None else {}
            if token:headers["Authorization"]="Bearer "+token
            req=urllib.request.Request(f"http://127.0.0.1:{port}"+path,data=data,headers=headers,method=method)
            try:
                with urllib.request.urlopen(req,timeout=10) as r:
                    raw=r.read();return r.status,(json.loads(raw) if r.headers.get_content_type()=="application/json" else raw),r.headers
            except urllib.error.HTTPError as e:return e.code,json.loads(e.read()),e.headers
        yield request
    finally:
        proc.terminate()
        try:out,err=proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:proc.kill();out,err=proc.communicate()
        assert not out.strip() and not err.strip(),"unexpected logs"
def login(req,user,pw):
    s,r,_=req("POST","/auth/login",{"username":user,"password":pw});assert s==200
    return r["token"]
def main():
    pl={"model":"lumina","messages":[{"role":"user","content":"Привет"},{"role":"assistant","content":"Добрый день"},{"role":"user","content":"Что такое круг?"}],"max_tokens":24}
    pu={"model":"uria","prompt":"зелёный круг по центру","seed":123}
    lumkey=secrets.token_urlsafe(36);uriakey=secrets.token_urlsafe(36);pw=secrets.token_urlsafe(24)
    state=StubState(lumkey,uriakey);stub=make_server(state);thread=threading.Thread(target=stub.serve_forever,daemon=True);thread.start()
    url="http://127.0.0.1:"+str(stub.server_address[1])
    env={"CEREBRA_GATEWAY_TEST_STUB":"1","CEREBRA_GATEWAY_TIMEOUT_SECONDS":"1","CEREBRA_LUMINA_UPSTREAM_URL":url,"CEREBRA_LUMINA_UPSTREAM_TOKEN":lumkey,"CEREBRA_LUMINA_UPSTREAM_REVISION":LUMINA_REV,"CEREBRA_URIA_UPSTREAM_URL":url,"CEREBRA_URIA_UPSTREAM_TOKEN":uriakey,"CEREBRA_URIA_UPSTREAM_REVISION":URIA_REV}
    try:
        for e in ({**env,"CEREBRA_LUMINA_UPSTREAM_URL":"http://192.0.2.1:1234"},{**env,"CEREBRA_GATEWAY_TEST_STUB":"0","CEREBRA_LUMINA_UPSTREAM_URL":"https://example.com"},{**env,"CEREBRA_LUMINA_UPSTREAM_URL":url+"/arbitrary"},{**env,"CEREBRA_LUMINA_UPSTREAM_URL":url+"/?token=bad"}):
            try:Gateway.from_env(e);raise AssertionError("unsafe config allowed")
            except ValueError:pass
        verify("endpoint allowlist denies arbitrary host, path, query and non-loopback stub",True)
        with tempfile.TemporaryDirectory(prefix="cerebra-gateway-test-") as tmp:
            db=Path(tmp)/"test.sqlite3";store=Store(db)
            for u,role in (("dummy-admin","admin"),("dummy-alice","user"),("dummy-bob","user")):store.create_account(u,pw,role)
            with run_gateway(db,env) as req:
                a1=login(req,"dummy-alice",pw);a2=login(req,"dummy-alice",pw);b=login(req,"dummy-bob",pw);ta=login(req,"dummy-admin",pw)
                verify("gateway configured state without claiming real inference",req("GET","/health")[1]["upstream_configured"]==["lumina","uria"] and req("GET","/health")[1]["model_inference"] is False)
                verify("Alice finite limit set to3",req("POST","/admin/accounts/limits",{"username":"dummy-alice","limit":3},ta)[0]==200)
                verify("unauthorized model request never reaches upstream",req("POST","/v1/chat",pl)[0]==401 and state.counts=={"lumina":0,"uria":0})
                invalid=[
                    ("/v1/chat",{**pl,"url":"http://127.0.0.1:1"}),("/v1/chat",{**pl,"model":"other"}),("/v1/chat",{**pl,"max_tokens":True}),
                    ("/v1/chat",{**pl,"messages":[{"role":"system","content":"test"}]}),("/v1/chat",{**pl,"messages":[{"role":"user","content":"x"*4097}]}),
                    ("/v1/chat",{**pl,"messages":[{"role":"user","content":a1}]}),("/v1/chat",{**pl,"messages":[{"role":"user","content":lumkey}]}),
                    ("/v1/images/generate",{**pu,"seed":True}),("/v1/images/generate",{**pu,"prompt":"неподдерживаемая картинка"}),("/v1/images/generate",{**pu,"upstream":"https://example.com"})
                ]
                invalid_status=[req("POST",path,body,a1)[0] for path,body in invalid]
                print("invalid statuses",invalid_status,flush=True)
                verify("10 invalid requests blocked before dispatch and quota",all(x in (400,413) for x in invalid_status) and state.counts=={"lumina":0,"uria":0} and req("GET","/auth/limits",token=a1)[1]["used"]==0)
                status,r,h=req("POST","/v1/chat",pl,a1)
                verify("valid Lumina contract forwarded exactly once",status==200 and r["model"]=="lumina" and r["revision"]==LUMINA_REV and r["choices"][0]["message"]["role"]=="assistant" and "ТЕСТОВАЯ ЗАГЛУШКА" in r["choices"][0]["message"]["content"] and state.counts["lumina"]==1 and state.last_payload["lumina"]==pl)
                verify("real response telemetry shape retained",r["usage"]["total_tokens"]==16 and r["timings"]["tokens_per_second"]==10 and h.get("Cache-Control")=="no-store")
                status,raw,h=req("POST","/v1/images/generate",pu,a2)
                verify("valid RGB8 PNG forwarded unmodified with all Uria headers",status==200 and valid_png32(raw) and h["X-Uria-Model"]=="uria" and h["X-Uria-Revision"]==URIA_REV and h["X-Uria-Width"]==h["X-Uria-Height"]==h["X-Uria-Steps"]=="32" and h["X-Uria-Seed"]=="123" and float(h["X-Uria-Generation-Ms"])==10.5)
                verify("seed and normalized grammar forwarded",state.last_payload["uria"]=={"model":"uria","prompt":"зелёный круг поцентру","seed":123} and state.counts["uria"]==1)
                verify("chat alias dispatches same configured endpoint",req("POST","/v1/chat/completions",pl,a1)[0]==200 and state.counts["lumina"]==2)
                verify("fourth request across two tokens and aliases denied before upstream",req("POST","/generate",pu,a2)[0]==429 and state.counts=={"lumina":2,"uria":1} and req("GET","/auth/limits",token=a1)[1]["used"]==3)
                verify("separate Bob quota unaffected",req("GET","/auth/limits",token=b)[1]["used"]==0)
                # Each valid attempt is charged once even if upstream returns error; no implicit retry/refund.
                trials=[("lumina","busy",429),("lumina","auth_fail",502),("lumina","invalid",502),("lumina","secret_echo",502),("lumina","oversize",502),("lumina","redirect",502),("lumina","delay",504),("uria","invalid",502),("uria","invalid_png",502)]
                used=0
                for model,mode,expected in trials:
                    state.mode[model]=mode;before=state.counts[model]
                    path="/v1/chat" if model=="lumina" else "/v1/images/generate";body=pl if model=="lumina" else pu
                    status,r,_=req("POST",path,body,b);used+=1;state.mode[model]="good"
                    verify("error "+model+" "+mode+" sanitized, no retries, quota charged once",status==expected and set(r)=={"error"} and lumkey not in str(r) and uriakey not in str(r) and state.counts[model]==before+1 and req("GET","/auth/limits",token=b)[1]["used"]==used)
                state.mode["lumina"]="bad_telemetry"
                status,r,_=req("POST","/v1/chat",pl,b);used+=1;state.mode["lumina"]="good"
                verify("invalid optional telemetry removed rather than fabricated",status==200 and "usage" not in r and "timings" not in r and req("GET","/auth/limits",token=b)[1]["used"]==used)
                verify("account ban prevents future gateway dispatch",req("POST","/admin/accounts/block",{"username":"dummy-alice"},ta)[0]==200)
                before=sum(state.counts.values());verify("blocked account cannot reach any upstream",req("POST","/v1/chat",pl,a1)[0]==401 and sum(state.counts.values())==before)
            # Omit Uria config completely. Missing endpoint does not consume quota or dispatch.
            env2={**env,**{f"CEREBRA_URIA_UPSTREAM_{k}":"" for k in ("URL","TOKEN","REVISION")}}
            with run_gateway(db,env2) as req:
                b2=login(req,"dummy-bob",pw);before=req("GET","/auth/limits",token=b2)[1]["used"];n=state.counts["uria"]
                verify("unconfigured model fails closed, no charge or dispatch",req("POST","/v1/images/generate",pu,b2)[0]==503 and req("GET","/auth/limits",token=b2)[1]["used"]==before and state.counts["uria"]==n)
            all_bytes=b"".join(p.read_bytes() for p in Path(tmp).glob("test.sqlite3*") if p.is_file())
            verify("upstream credentials never persisted in auth DB",lumkey.encode() not in all_bytes and uriakey.encode() not in all_bytes)
    finally:stub.shutdown();stub.server_close();thread.join(2)
    (BASE/"gateway-result.json").write_text(json.dumps({"passed":len(checks),"total":len(checks),"tests":checks,"scope":"real localhost HTTP gateway process, fixture upstream only, no production model calls"},indent=2))
    print("TOTAL",len(checks),"/",len(checks))
if __name__=="__main__":main()

