"""Draft Uria V3 service. Cannot start before a reviewed trained release is pinned."""
import hashlib,hmac,io,json,os,re,sys,threading,time
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import numpy as np
import onnxruntime as ort
from PIL import Image
from sampler_v3 import sample
# Replace only after trained V3 quality, parity, hash and Docker CPU gates pass.
APPROVED_MANIFEST_SHA256="719eba095f7f3d2f23dc5e51e52071363d3f7c5ae650f54c8876352b4fb22288"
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
manifest_path=DIR/"release.json"
if not re.fullmatch(r"[a-f0-9]{64}",APPROVED_MANIFEST_SHA256) or sha(manifest_path)!=APPROVED_MANIFEST_SHA256:
 sys.exit("No reviewed trained V3 release pinned; not started.")
manifest=json.loads(manifest_path.read_text())
REVISION=manifest["checkpoint_sha256"]
SCALE=manifest["cfg_scale"]
if (manifest["mode"]!="APPROVED_TRAINED_V3" or manifest["parameters"]!=20871843 or
    manifest["prediction"]!="x0" or manifest["training_steps"]!=2400 or
    manifest["vocab"]!=VOCAB or SCALE not in (1,2) or manifest["resolution"]!=32 or manifest["steps"]!=32 or
    not re.fullmatch(r"[a-f0-9]{64}",REVISION)):
 sys.exit("Invalid V3 release; not started.")
FILES={"uria-external.onnx":manifest["graph_sha256"],"uria-weights.bin":manifest["weights_sha256"],"schedule.npz":manifest["schedule_sha256"]}
for name,expected in FILES.items():
 if sha(DIR/name)!=expected:sys.exit("Uria V3 model integrity failed; not started.")
so=ort.SessionOptions();so.intra_op_num_threads=1;so.inter_op_num_threads=1
so.enable_cpu_mem_arena=False;so.enable_mem_pattern=False
so.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
so.add_session_config_entry("session.disable_prepacking","1")
SESSION=ort.InferenceSession(str(DIR/"uria-external.onnx"),sess_options=so,providers=["CPUExecutionProvider"])
# Exact float32 schedule exported from the verified training code.
with np.load(DIR/"schedule.npz",allow_pickle=False) as schedule:
 ABAR=schedule["abar"];TS=schedule["ts"]
if ABAR.shape!=(1000,) or ABAR.dtype!=np.float32 or TS.shape!=(32,) or TS.dtype!=np.int64 or TS[0]!=999 or TS[-1]!=0:
 sys.exit("Invalid pinned schedule")
def tokenize(prompt):
 if not isinstance(prompt,str) or len(prompt)>100 or SECRET in prompt:raise ValueError(GRAMMAR)
 parts=prompt.strip().lower().replace("зеленый","зелёный").replace("желтый","жёлтый").replace("по центру","поцентру").split()
 if len(parts)!=3 or parts[0] not in tuple(VOCAB)[:4] or parts[1] not in tuple(VOCAB)[4:7] or parts[2] not in tuple(VOCAB)[7:]:raise ValueError(GRAMMAR)
 return np.array([[VOCAB[w] for w in parts]],dtype=np.int64)
def generate(tokens,seed):
 start=time.monotonic()
 x=np.random.default_rng(seed).standard_normal((1,3,32,32),dtype=np.float32)
 x=sample(SESSION,x,tokens,ABAR,TS,SCALE,deadline=start+75)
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
  self.result(200,{"status":"ready","model":"uria","revision":REVISION,"resolution":32,"steps":32,"busy":LOCK.locked(),"experimental":True,"parameters":20871843,"prediction":"x0","cfg_scale":SCALE})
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
