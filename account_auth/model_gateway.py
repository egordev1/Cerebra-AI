"""Optional Cerebra authenticated gateway adapter. No deployment, no direct user URLs."""
import io,json,math,os,queue,re,ssl,struct,threading,time,urllib.error,urllib.parse,urllib.request,zlib
from dataclasses import dataclass,field
from auth_server import APIError
REV=re.compile(r"^[a-f0-9]{64}$")
KEY=re.compile(r"^[!-~]{32,256}$")
TOKEN_TEXT=re.compile(r"cbr_[A-Za-z0-9_-]{43}")
OWN_HOSTS={"lumina":"cerebra-lumina10m.onrender.com","uria":"cerebra-uria58m.onrender.com"}
ROUTES={"/v1/chat":"lumina","/v1/chat/completions":"lumina","/v1/images/generate":"uria","/generate":"uria"}
UPSTREAM_PATH={"lumina":"/v1/chat","uria":"/v1/images/generate"}
PNG_SIGNATURE=b"\x89PNG\r\n\x1a\n"
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None
@dataclass(frozen=True)
class Endpoint:
    base:str
    token:str=field(repr=False)
    revision:str

def endpoint(model,url,token,revision,test_stub=False):
    if not isinstance(url,str) or not KEY.fullmatch(token or "") or not REV.fullmatch(revision or ""):
        raise ValueError("Invalid gateway endpoint configuration")
    try:
        p=urllib.parse.urlsplit(url);port=p.port
    except ValueError:raise ValueError("Invalid gateway endpoint configuration")
    if p.username is not None or p.password is not None or p.path not in ("","/") or p.query or p.fragment:
        raise ValueError("Gateway base URL must not include path, parameters or credentials")
    if test_stub:
        if p.scheme!="http" or p.hostname!="127.0.0.1" or not port:raise ValueError("Test stubs must be explicit HTTP loopback")
    elif p.scheme!="https" or p.hostname!=OWN_HOSTS[model] or port not in (None,443):
        raise ValueError("Only pinned Cerebra HTTPS upstream host allowed")
    return Endpoint(url.rstrip("/"),token,revision)

def no_secret(text,secrets):
    return not TOKEN_TEXT.search(text) and all(t not in text for t in secrets if t)

def finite(x):return type(x) in (int,float) and math.isfinite(x)
def uint32(x):return type(x) is int and 0<=x<=4294967295

class Gateway:
    def __init__(self,endpoints,timeout=90):
        self.endpoints=endpoints;self.timeout=timeout
        if not (0<timeout<=100):raise ValueError("Gateway timeout out of bounds")
        # No proxy from environment and no redirect (even to another trusted host).
        self.upstream_slots=threading.BoundedSemaphore(4)
    @classmethod
    def from_env(cls,environ=None):
        env=os.environ if environ is None else environ;test_stub=env.get("CEREBRA_GATEWAY_TEST_STUB")=="1";endpoints={}
        for model in OWN_HOSTS:
            prefix="CEREBRA_"+model.upper()+"_UPSTREAM_"
            vals=[env.get(prefix+k,"") for k in ("URL","TOKEN","REVISION")]
            if any(vals):endpoints[model]=endpoint(model,*vals,test_stub=test_stub)
        if not endpoints:raise ValueError("No complete model endpoint configured")
        try:timeout=float(env.get("CEREBRA_GATEWAY_TIMEOUT_SECONDS","90"))
        except ValueError:raise ValueError("Invalid timeout")
        return cls(endpoints,timeout)
    def validate(self,route,body,session_secret):
        model=ROUTES[route];ep=self.endpoints.get(model)
        if ep is None:raise APIError(503,"model_not_configured")
        if not isinstance(body,dict):raise APIError(400,"invalid_fields")
        secrets=[session_secret]+[x.token for x in self.endpoints.values()]
        if model=="lumina":
            if set(body)-{"model","messages","max_tokens"} or body.get("model","lumina")!="lumina":raise APIError(400,"invalid_model_request")
            msgs=body.get("messages");limit=body.get("max_tokens",128)
            if type(limit) is not int or not 1<=limit<=128 or not isinstance(msgs,list) or not 1<=len(msgs)<=7 or len(msgs)%2!=1:raise APIError(400,"invalid_model_request")
            clean=[]
            for i,msg in enumerate(msgs):
                expected="assistant" if i%2 else "user"
                if not isinstance(msg,dict) or set(msg)!={"role","content"} or msg.get("role")!=expected or not isinstance(msg.get("content"),str):raise APIError(400,"invalid_messages")
                text=msg["content"]
                try:n=len(text.encode("utf-8"))
                except UnicodeError:raise APIError(400,"invalid_messages")
                if not text.strip() or n>4096 or not no_secret(text,secrets):raise APIError(400,"invalid_messages")
                clean.append({"role":expected,"content":text})
            payload={"model":"lumina","messages":clean,"max_tokens":limit};cap=16384
        else:
            if set(body)-{"model","prompt","seed"} or body.get("model")!="uria" or not isinstance(body.get("prompt"),str):raise APIError(400,"invalid_model_request")
            p=body["prompt"]
            if len(p)>100 or not no_secret(p,secrets):raise APIError(400,"invalid_prompt")
            parts=p.strip().lower().replace("зеленый","зелёный").replace("желтый","жёлтый").replace("по центру","поцентру").split()
            if len(parts)!=3 or parts[0] not in ("красный","зелёный","синий","жёлтый") or parts[1] not in ("круг","квадрат","треугольник") or parts[2] not in ("слева","поцентру","справа"):
                raise APIError(400,"invalid_prompt")
            payload={"model":"uria","prompt":" ".join(parts)}
            if "seed" in body:
                if not uint32(body["seed"]):raise APIError(400,"invalid_seed")
                payload["seed"]=body["seed"]
            cap=2048
        data=json.dumps(payload,ensure_ascii=False,separators=(",",":")).encode()
        if len(data)>cap:raise APIError(413,"request_size_invalid")
        return model,ep,data
    def forward(self,prepared,session_secret,charge=None):
        # Bounded background transport isolates worst-case DNS, TLS/header/body read stalls.
        # Return at caller deadline even if DNS/socket remains stuck; worker keeps its slot
        # until actual exit, so timeouts never create unbounded threads or retries.
        if not self.upstream_slots.acquire(blocking=False):raise APIError(503,"upstream_busy")
        try:
            if charge is not None:charge()
        except BaseException:
            self.upstream_slots.release();raise
        result=queue.Queue(maxsize=1);deadline=time.monotonic()+self.timeout
        def run():
            try:
                if time.monotonic()>=deadline:raise APIError(504,"upstream_timeout")
                result.put((True,self._forward(prepared,session_secret,deadline)))
            except APIError as exc:result.put((False,exc))
            except BaseException:result.put((False,APIError(502,"upstream_failed")))
            finally:self.upstream_slots.release()
        try:threading.Thread(target=run,daemon=True).start()
        except BaseException:self.upstream_slots.release();raise APIError(502,"upstream_failed")
        try:ok,value=result.get(timeout=max(0,deadline-time.monotonic()))
        except queue.Empty:raise APIError(504,"upstream_timeout")
        if not ok:raise value
        return value
    def _forward(self,prepared,session_secret,deadline):
        model,ep,data=prepared;request=urllib.request.Request(ep.base+UPSTREAM_PATH[model],data=data,headers={"Content-Type":"application/json","Authorization":"Bearer "+ep.token,"Accept":"application/json" if model=="lumina" else "image/png"},method="POST")
        cap=65536 if model=="lumina" else 131072
        try:
            opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect(),urllib.request.HTTPSHandler(context=ssl.create_default_context()))
            with opener.open(request,timeout=max(0.001,deadline-time.monotonic())) as response:
                if response.status!=200:raise APIError(502,"upstream_invalid_response")
                raw_len=response.headers.get("Content-Length")
                if raw_len is not None:
                    try:n=int(raw_len)
                    except (ValueError,TypeError):raise APIError(502,"upstream_invalid_response")
                    if n<1 or n>cap:raise APIError(502,"upstream_response_too_large")
                chunks=[];size=0
                while True:
                    if time.monotonic()>=deadline:raise APIError(504,"upstream_timeout")
                    chunk=response.read(min(8192,cap+1-size))
                    if not chunk:break
                    size+=len(chunk)
                    if size>cap:raise APIError(502,"upstream_response_too_large")
                    chunks.append(chunk)
                raw=b"".join(chunks);headers=response.headers
                if raw_len is not None and len(raw)!=int(raw_len):raise APIError(502,"upstream_invalid_response")
                if model=="lumina":return self.lumina(raw,headers,ep,session_secret)
                return self.uria(raw,headers,ep)
        except urllib.error.HTTPError as e:
            # Never relay error body, upstream response headers, location or upstream credential.
            mapping={400:(400,"upstream_bad_request"),413:(413,"upstream_request_too_large"),415:(415,"upstream_bad_content_type"),422:(422,"upstream_invalid_text"),429:(429,"upstream_busy"),503:(503,"upstream_unavailable"),504:(504,"upstream_timeout")}
            status,code=mapping.get(e.code,(502,"upstream_auth_failed" if e.code==401 else "upstream_failed"))
            e.close();raise APIError(status,code)
        except (TimeoutError,):
            raise APIError(504,"upstream_timeout")
        except urllib.error.URLError as e:
            raise APIError(504 if isinstance(e.reason,TimeoutError) else 502,"upstream_timeout" if isinstance(e.reason,TimeoutError) else "upstream_unavailable")
        except APIError:raise
        except (OSError,ValueError,UnicodeError,json.JSONDecodeError):
            raise APIError(502,"upstream_invalid_response")
    def lumina(self,raw,headers,ep,session_secret):
        if headers.get_content_type()!="application/json":raise APIError(502,"upstream_invalid_response")
        try:r=json.loads(raw.decode("utf-8"))
        except (ValueError,UnicodeError):raise APIError(502,"upstream_invalid_response")
        if not isinstance(r,dict) or r.get("model")!="lumina" or r.get("revision")!=ep.revision:raise APIError(502,"upstream_invalid_response")
        choices=r.get("choices")
        if not isinstance(choices,list) or len(choices)!=1 or not isinstance(choices[0],dict):raise APIError(502,"upstream_invalid_response")
        c=choices[0];m=c.get("message")
        if type(c.get("index")) is not int or c["index"]!=0 or c.get("finish_reason") not in ("stop","length") or not isinstance(m,dict) or m.get("role")!="assistant" or not isinstance(m.get("content"),str) or not m["content"].strip():
            raise APIError(502,"upstream_invalid_response")
        try:m["content"].encode("utf-8")
        except UnicodeError:raise APIError(502,"upstream_invalid_response")
        if not no_secret(m["content"],[session_secret]+[x.token for x in self.endpoints.values()]):raise APIError(502,"upstream_invalid_response")
        out={"model":"lumina","revision":ep.revision,"choices":[{"index":0,"message":{"role":"assistant","content":m["content"]},"finish_reason":c["finish_reason"]}]}
        u=r.get("usage");t=r.get("timings")
        if isinstance(u,dict) and isinstance(t,dict):
            p,cnt,total=(u.get(x) for x in ("prompt_tokens","completion_tokens","total_tokens"));g,f,s=(t.get(x) for x in ("generation_ms","prefill_ms","tokens_per_second"))
            if all(type(x) is int for x in (p,cnt,total)) and 2<=p<=512 and 1<=cnt<=128 and total==p+cnt<=512 and all(finite(x) for x in (g,f,s)) and g>0 and f>=0 and s>=0 and abs(s-cnt*1000/g)<=max(1e-8,abs(s)*1e-8):
                out["usage"]={"prompt_tokens":p,"completion_tokens":cnt,"total_tokens":total};out["timings"]={"generation_ms":g,"prefill_ms":f,"tokens_per_second":s}
        return "application/json; charset=utf-8",json.dumps(out,ensure_ascii=False,separators=(",",":")).encode(),{}
    def uria(self,raw,headers,ep):
        if headers.get_content_type()!="image/png":raise APIError(502,"upstream_invalid_response")
        if headers.get("X-Uria-Model")!="uria" or headers.get("X-Uria-Revision")!=ep.revision or any(headers.get("X-Uria-"+x)!="32" for x in ("Width","Height","Steps")):
            raise APIError(502,"upstream_invalid_response")
        try:
            seed=int(headers.get("X-Uria-Seed",""));ms=float(headers.get("X-Uria-Generation-Ms",""))
        except ValueError:raise APIError(502,"upstream_invalid_response")
        if not uint32(seed) or not finite(ms) or ms<0 or not valid_png32(raw):raise APIError(502,"upstream_invalid_response")
        out={"X-Uria-Model":"uria","X-Uria-Revision":ep.revision,"X-Uria-Width":"32","X-Uria-Height":"32","X-Uria-Steps":"32","X-Uria-Seed":str(seed),"X-Uria-Generation-Ms":str(ms)}
        return "image/png",raw,out

def valid_png32(raw):
    # Current Uria contract: RGB8 32×32, non-interlaced, no ancillary/animation chunks.
    # Limit decompression size to expected scanline bytes, validate CRC and complete stream.
    if not raw.startswith(PNG_SIGNATURE):return False
    pos=8;seen_header=False;seen_end=False;compressed=[]
    try:
        while pos<len(raw):
            if pos+12>len(raw):return False
            n=struct.unpack(">I",raw[pos:pos+4])[0];kind=raw[pos+4:pos+8];end=pos+12+n
            if end>len(raw):return False
            data=raw[pos+8:pos+8+n];crc=struct.unpack(">I",raw[pos+8+n:end])[0]
            if zlib.crc32(kind+data)&0xffffffff!=crc:return False
            if kind==b"IHDR":
                if seen_header or pos!=8 or n!=13 or struct.unpack(">IIBBBBB",data)!=(32,32,8,2,0,0,0):return False
                seen_header=True
            elif kind==b"IDAT":
                if not seen_header or seen_end:return False
                compressed.append(data)
            elif kind==b"IEND":
                if n!=0 or not compressed or end!=len(raw):return False
                seen_end=True;break
            else:return False
            pos=end
        if not seen_end:return False
        d=zlib.decompressobj();pixels=d.decompress(b"".join(compressed),3105)
        return len(pixels)==3104 and d.eof and not d.unused_data and not d.unconsumed_tail and all(pixels[i*97]<=4 for i in range(32))
    except (ValueError,struct.error,zlib.error):return False

