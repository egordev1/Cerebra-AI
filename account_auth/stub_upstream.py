"""Explicit local-only model fixture; does not run models or use production credentials."""
import argparse,hashlib,hmac,json,os,re,struct,threading,time,zlib
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
LUMINA_REV=hashlib.sha256(b"cerebra-local-stub-lumina").hexdigest()
URIA_REV=hashlib.sha256(b"cerebra-local-stub-uria").hexdigest()
def chunk(kind,data):
    return struct.pack(">I",len(data))+kind+data+struct.pack(">I",zlib.crc32(kind+data)&0xffffffff)
def png32():
    raw=b"".join(b"\x00"+bytes([20,70,120])*32 for _ in range(32))
    return b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",32,32,8,2,0,0,0))+chunk(b"IDAT",zlib.compress(raw))+chunk(b"IEND",b"")
class StubState:
    def __init__(self,lumina_token,uria_token):
        if not all(re.fullmatch(r"[!-~]{32,256}",t or "") for t in (lumina_token,uria_token)):raise ValueError("Explicit dummy tokens required")
        self.tokens={"lumina":lumina_token,"uria":uria_token};self.mode={"lumina":"good","uria":"good"};self.counts={"lumina":0,"uria":0};self.last_payload={};self.lock=threading.Lock()
class StubHandler(BaseHTTPRequestHandler):
    def log_message(self,*a):pass
    def send_data(self,status,raw,ctype,headers=None):
        self.send_response(status);self.send_header("Content-Type",ctype);self.send_header("Content-Length",str(len(raw)))
        for k,v in (headers or {}).items():self.send_header(k,v)
        self.end_headers()
        try:self.wfile.write(raw)
        except (BrokenPipeError,ConnectionResetError):pass
    def do_POST(self):
        model={"/v1/chat":"lumina","/v1/images/generate":"uria"}.get(self.path)
        if model is None:return self.send_data(404,b"{}","application/json")
        state=self.server.state
        if not hmac.compare_digest(self.headers.get("Authorization",""),"Bearer "+state.tokens[model]):return self.send_data(401,b"{}","application/json")
        n=int(self.headers.get("Content-Length","0"));body=json.loads(self.rfile.read(n))
        with state.lock:
            state.counts[model]+=1;state.last_payload[model]=body;mode=state.mode[model]
        if mode=="delay":time.sleep(2.2)
        if mode=="redirect":return self.send_data(302,b"","application/json",{"Location":"http://127.0.0.1:1/leak"})
        if mode=="oversize":return self.send_data(200,b"x"*140000,"application/json")
        if mode=="busy":return self.send_data(429,b'{"error":{"code":"busy"}}',"application/json")
        if mode=="auth_fail":return self.send_data(401,b"{}","application/json")
        if model=="lumina":
            result={"model":"lumina","revision":LUMINA_REV,"choices":[{"index":0,"message":{"role":"assistant","content":"ЛОКАЛЬНАЯ ТЕСТОВАЯ ЗАГЛУШКА (не ответ модели)."},"finish_reason":"stop"}],"usage":{"prompt_tokens":12,"completion_tokens":4,"total_tokens":16},"timings":{"generation_ms":400,"prefill_ms":10,"tokens_per_second":10}}
            if mode=="invalid":result["revision"]="wrong"
            if mode=="secret_echo":result["choices"][0]["message"]["content"]=state.tokens[model]
            if mode=="bad_telemetry":result["timings"]["tokens_per_second"]=99999
            return self.send_data(200,json.dumps(result,ensure_ascii=False).encode(),"application/json")
        headers={"X-Uria-Model":"uria","X-Uria-Revision":URIA_REV,"X-Uria-Width":"32","X-Uria-Height":"32","X-Uria-Steps":"32","X-Uria-Seed":str(body.get("seed",1234)),"X-Uria-Generation-Ms":"10.5"}
        raw=png32()
        if mode=="invalid":headers["X-Uria-Width"]="128"
        if mode=="invalid_png":raw=raw[:-7]
        return self.send_data(200,raw,"image/png",headers)
def make_server(state,port=0):
    server=ThreadingHTTPServer(("127.0.0.1",port),StubHandler);server.state=state;return server
if __name__=="__main__":
    p=argparse.ArgumentParser(description="Loopback-only dummy upstream fixture, NOT model inference");p.add_argument("--port",type=int,default=0);a=p.parse_args()
    state=StubState(os.environ.get("STUB_LUMINA_TOKEN",""),os.environ.get("STUB_URIA_TOKEN",""));server=make_server(state,a.port)
    print("READY "+str(server.server_address[1])+" "+LUMINA_REV+" "+URIA_REV,flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()

