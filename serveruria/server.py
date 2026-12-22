"""Experimental Uria V1 own model, exact ONNX exporter output, offline inference."""
import hashlib,hmac,io,json,os,re,sys,threading,time
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import numpy as np
import onnxruntime as ort
from PIL import Image
REVISION="726e3f1f1ded3b766d730e5529cf6b7f0c8c7a1c7f156fedf60d3d294cf3ad2c"
FILES={"uria-external.onnx":"d0ee464628411ba5c79aeec053c1ecc965ac42bb559d8293d76b5612f2575a59","uria-weights.bin":"938f1b23fbe51be4e35761f73968449508c6cce925208a5c9ac84ec0aea2419a"}
VOCAB={word:i+1 for i,word in enumerate(("красный","зелёный","синий","жёлтый","круг","квадрат","треугольник","слева","поцентру","справа"))}
GRAMMAR="Только цвет, фигура и положение, например: красный круг слева."
SECRET=os.environ.get("URIA_API_TOKEN","")
if not re.fullmatch(r"[!-~]{32,256}",SECRET):sys.exit("Set URIA_API_TOKEN; not started.")
DIR=Path(os.environ.get("URIA_MODEL_DIR",str(Path(__file__).parent))).resolve()
LOCK=threading.Lock()
def sha(path):
 h=hashlib.sha256()
 with path.open("rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
 return h.hexdigest()
for name,expected in FILES.items():
 if sha(DIR/name)!=expected:sys.exit("Uria model integrity failed; not started.")
so=ort.SessionOptions();so.intra_op_num_threads=1;so.inter_op_num_threads=1
so.enable_cpu_mem_arena=False;so.enable_mem_pattern=False
so.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
so.add_session_config_entry("session.disable_prepacking","1")
SESSION=ort.InferenceSession(str(DIR/"uria-external.onnx"),sess_options=so,providers=["CPUExecutionProvider"])
# PyTorch's original schedule and sampler, FP32 tensors; initial Gaussian uses PCG64.
ABAR=np.cumprod(1-np.linspace(.0001,.02,1000,dtype=np.float32),dtype=np.float32)
TS=np.rint(np.linspace(999,0,32)).astype(np.int64)
def tokenize(prompt):
 if not isinstance(prompt,str) or len(prompt)>100 or SECRET in prompt:raise ValueError(GRAMMAR)
 parts=prompt.strip().lower().replace("зеленый","зелёный").replace("желтый","жёлтый").replace("по центру","поцентру").split()
 if len(parts)!=3 or parts[0] not in tuple(VOCAB)[:4] or parts[1] not in tuple(VOCAB)[4:7] or parts[2] not in tuple(VOCAB)[7:]:raise ValueError(GRAMMAR)
 return np.array([[VOCAB[w] for w in parts]],dtype=np.int64)
def generate(tokens,seed):
 start=time.monotonic()
 x=np.random.default_rng(seed).standard_normal((1,3,32,32),dtype=np.float32)
 for i,t in enumerate(TS):
  if time.monotonic()-start>75:raise TimeoutError("Generation deadline")
  a=ABAR[t];prev=ABAR[TS[i+1]] if i+1<len(TS) else np.float32(1)
  pred=SESSION.run(["pred"],{"x":x,"t":np.array([t],dtype=np.int64),"tokens":tokens})[0]
  x0=np.clip((x-np.sqrt(1-a,dtype=np.float32)*pred)/np.sqrt(a),-1,1)
  eps=(x-np.sqrt(a)*x0)/max(np.sqrt(1-a,dtype=np.float32),1e-8)
  x=np.sqrt(prev)*x0+np.sqrt(1-prev,dtype=np.float32)*eps
 if not np.isfinite(x).all():raise ValueError("Nonfinite image")
 img=np.rint((np.clip(x[0].transpose(1,2,0),-1,1)+1)*127.5).clip(0,255).astype(np.uint8)
 buf=io.BytesIO();Image.fromarray(img).save(buf,format="PNG")
 return buf.getvalue(),(time.monotonic()-start)*1000
class Handler(BaseHTTPRequestHandler):
 protocol_version="HTTP/1.0"
 def setup(self):
  super().setup();self.connection.settimeout(12)
 def log_message(self,*a):pass
 def log_error(self,*a):pass
 def result(self,code,body,ctype="application/json; charset=utf-8",headers=None):
  if not isinstance(body,bytes):body=json.dumps(body,ensure_ascii=False).encode()
  self.send_response(code);self.send_header("Content-Type",ctype);self.send_header("Content-Length",str(len(body)))
  self.send_header("Cache-Control","no-store");self.send_header("X-Content-Type-Options","nosniff");self.send_header("Connection","close")
  for k,v in (headers or {}).items():self.send_header(k,str(v))
  self.end_headers();self.wfile.write(body)
 def error_json(self,code,kind,message):self.result(code,{"error":{"code":kind,"message":message}})
 def do_GET(self):
  if self.path!="/health":return self.error_json(404,"not_found","Метод не найден")
  self.result(200,{"status":"ready","model":"uria","revision":REVISION,"resolution":32,"steps":32,"busy":LOCK.locked(),"experimental":True})
 def do_POST(self):
  if self.path not in ("/v1/images/generate","/generate"):return self.error_json(404,"not_found","Метод не найден")
  auth=self.headers.get("Authorization","")
  if not hmac.compare_digest(auth.encode("utf-8"),("Bearer "+SECRET).encode("ascii")):return self.error_json(401,"unauthorized","Неверный API-токен")
  if self.headers.get("Content-Type","").split(";")[0].strip().lower()!="application/json" or self.headers.get("Transfer-Encoding"):return self.error_json(415,"bad_content_type","Нужен JSON")
  try:n=int(self.headers.get("Content-Length",""))
  except ValueError:return self.error_json(400,"bad_request","Нужна длина запроса")
  if not 1<=n<=2048:return self.error_json(413,"request_too_large","Запрос слишком длинный")
  if not LOCK.acquire(False):return self.error_json(429,"busy","Uria занята. Попробуйте позже.")
  try:
   try:
    obj=json.loads(self.rfile.read(n).decode("utf-8"));assert isinstance(obj,dict)
    if set(obj)-{"model","prompt","seed"} or obj.get("model")!="uria":raise ValueError()
    token=tokenize(obj.get("prompt"))
    seed=obj.get("seed",int.from_bytes(os.urandom(4),"little"))
    if type(seed)!=int or not 0<=seed<=4294967295:raise ValueError()
   except (ValueError,TypeError,AssertionError,UnicodeError,TimeoutError):return self.error_json(400,"bad_request",GRAMMAR)
   try:png,ms=generate(token,seed)
   except TimeoutError:return self.error_json(504,"timeout","Uria не успела завершить генерацию.")
   except Exception:return self.error_json(500,"generation_failed","Uria не смогла завершить генерацию.")
   self.result(200,png,"image/png",{"X-Uria-Model":"uria","X-Uria-Revision":REVISION,"X-Uria-Seed":seed,"X-Uria-Generation-Ms":round(ms,2),"X-Uria-Width":32,"X-Uria-Height":32,"X-Uria-Steps":32})
  finally:LOCK.release()
class Server(ThreadingHTTPServer):
 daemon_threads=True
 request_queue_size=8
 # Bound even pre-auth socket resources; no unbounded simultaneous threads.
 def __init__(self,*args):self.slots=threading.BoundedSemaphore(8);super().__init__(*args)
 def process_request(self,request,address):
  if not self.slots.acquire(False):self.shutdown_request(request);return
  try:super().process_request(request,address)
  except BaseException:self.slots.release();raise
 def process_request_thread(self,request,address):
  try:super().process_request_thread(request,address)
  finally:self.slots.release()
 def handle_error(self,*args):pass
if __name__=="__main__":
 print("Uria verified and ready.",flush=True)
 Server((os.environ.get("HOST","0.0.0.0"),int(os.environ.get("PORT","10000"))),Handler).serve_forever()
