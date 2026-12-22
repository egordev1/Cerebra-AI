"""Reconstruct exact tested external tensor data from the pinned original FP16 checkpoint."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np,torch
PIN="ee036ef22d4c4aa63f4ea48fc4876eda5a5c4a847e73f1bab7631081754dfd89"
RELOADED="7d3e424ab1768e58e1a8159592a48cc4e296bfb39f2fb5e6bf795067308d32ee"
GRAPH="8f9f0cda397cc48283da473d0f9af9593373e37a580f4f6aee07e16063867ff0"
WEIGHTS="2642f1037106d68c3c1f75bcf07f3324019f286f6d23691742a35e080aab3f06"
SCHEDULE="226e4a43f539305930402dbddb898f96eeadd06f60c2c5b6d13ec0bbdfd4acd1"
VOCAB={word:i+1 for i,word in enumerate(("красный","зелёный","синий","жёлтый","круг","квадрат","треугольник","слева","поцентру","справа"))}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
 return h.hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--checkpoint",required=True);ap.add_argument("--inputs",required=True);ap.add_argument("--out",required=True);a=ap.parse_args()
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 src=Path(a.inputs);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 assert sha(a.checkpoint)==PIN
 ck=torch.load(a.checkpoint,map_location="cpu",weights_only=True,mmap=True)
 assert ck["format"]=="uria-pixel-ddpm-x0-v3" and ck["origin"]=="random_initialization_own_V2_partial_distillation"
 assert ck["config"]==dict(resolution=32,base=72,cond=192,vocab=16,mults=(1,2,3,4),diffusion_steps=1000)
 assert ck["training_steps"]==2400 and ck["vocab"]==VOCAB and ck["teacher_checkpoint_sha256"]=="51689249b97e30f32093db1f9f98e3760a3b97226929525255b4e5547182a088"
 h=hashlib.sha256()
 for name,t in ck["weights"].items():
  assert t.dtype==torch.float16 and torch.isfinite(t).all()
  h.update(name.encode());h.update(t.float().contiguous().numpy().tobytes())
 assert h.hexdigest()==RELOADED
 entries=json.loads((src/"weight-map.json").read_text())
 assert len(entries)==145
 pos=0
 with (out/"uria-weights.bin").open("xb") as f:
  for e in entries:
   assert e["offset"]==pos and e["transform"] in ("identity","transpose")
   arr=ck["weights"][e["source"]].float().numpy()
   if e["transform"]=="transpose":assert arr.ndim==2;arr=arr.T
   # Graph can reshape an initializer without changing its byte values.
   assert int(np.prod(e["shape"]))==arr.size
   b=arr.astype("<f4",copy=False).tobytes()
   assert len(b)==e["length"] and hashlib.sha256(b).hexdigest()==e["sha256"]
   f.write(b);pos+=len(b)
 assert pos==83436864 and sha(out/"uria-weights.bin")==WEIGHTS
 for name,digest in (("uria-external.onnx",GRAPH),("schedule.npz",SCHEDULE)):
  raw=base64.b64decode((src/(name+".base64")).read_text().strip(),validate=True)
  assert hashlib.sha256(raw).hexdigest()==digest
  (out/name).write_bytes(raw)
 print("Original checkpoint, exact reloaded tensor fingerprint, 145 external tensors, graph and schedule: verified.")
if __name__=="__main__":main()
