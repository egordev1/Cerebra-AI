"""Export verified own Lumina checkpoint to chunks for browser-local inference.

No foreign pretrained weights, no torch/pickle in browser. This tool runs only
on the build/training host and requires immutable checkpoint/tokenizer hashes.
"""
import argparse,hashlib,json,math,shutil
from pathlib import Path
import numpy as np
import torch

CONFIG=dict(width=320,layers=7,heads=10,context=512,vocab=2048)
PARAMS=10105920
def sha(data): return hashlib.sha256(data).hexdigest()
def file_sha(p):
    with open(p,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def expected_shapes():
    w=CONFIG["width"];out={"embed.weight":(2048,w),"pos.weight":(512,w),"head.weight":(2048,w)}
    for i in range(CONFIG["layers"]):
        p=f"blocks.{i}."
        for name,shape in {
          "norm.weight":(w,),"norm.bias":(w,),"qkv.weight":(3*w,w),"qkv.bias":(3*w,),
          "proj.weight":(w,w),"proj.bias":(w,),"ff.0.weight":(w,),"ff.0.bias":(w,),
          "ff.1.weight":(4*w,w),"ff.1.bias":(4*w,),"ff.3.weight":(w,4*w),"ff.3.bias":(w,),
        }.items():out[p+name]=shape
    out["blocks.7.weight"]=(w,);out["blocks.7.bias"]=(w,)
    return out

def export(checkpoint,tokenizer,out,checkpoint_sha,weights_sha,source_run,chunk_mib=4):
    checkpoint=Path(checkpoint);tokenizer=Path(tokenizer);out=Path(out)
    if not 4<=chunk_mib<=8:raise ValueError("Chunk must be 4–8 MiB")
    if out.exists():raise FileExistsError(out)
    actual_checkpoint=file_sha(checkpoint)
    if actual_checkpoint!=checkpoint_sha:raise ValueError("Invalid checkpoint file SHA256")
    th=file_sha(tokenizer)
    ck=torch.load(checkpoint,map_location="cpu",weights_only=True)
    if ck.get("format")!="lumina10m-v1" or ck.get("phase")!="dialog" or ck.get("config")!=CONFIG or ck.get("tokenizer_sha256")!=th:
        raise ValueError("Wrong checkpoint/version/tokenizer for Lumina10M dialogue")
    vocab=json.loads(tokenizer.read_text(encoding="utf-8"))
    if vocab.get("format")!="lumina-byte-bpe-v1" or len(vocab.get("merges",[]))+260!=2048:raise ValueError("Invalid tokenizer")
    shapes=expected_shapes();weights=ck["weights"]
    if set(weights)!=set(shapes):raise ValueError("Unexpected tensor names")
    metadata={};parts=[];model_hash=hashlib.sha256();offset=0
    # Preserve PyTorch ordered state_dict traversal so weights_sha matches training report.
    for name,value in weights.items():
        if not isinstance(value,torch.Tensor) or tuple(value.shape)!=shapes[name] or value.dtype!=torch.float32:
            raise ValueError("Invalid tensor: "+name)
        arr=value.detach().cpu().contiguous().numpy().astype("<f4",copy=False)
        if not np.isfinite(arr).all():raise ValueError("Nonfinite tensor")
        raw=arr.tobytes(order="C");model_hash.update(name.encode());model_hash.update(raw)
        metadata[name]=dict(shape=list(arr.shape),byte_offset=offset,byte_length=len(raw))
        parts.append(raw);offset+=len(raw)
    if offset!=PARAMS*4 or model_hash.hexdigest()!=weights_sha:raise ValueError("Training-report weight hash mismatch")
    binary=b"".join(parts)
    temp=out.with_name(out.name+".tmp")
    if temp.exists():raise FileExistsError(temp)
    temp.mkdir(parents=True)
    try:
        chunks=[];size=chunk_mib*1024*1024
        for i,start in enumerate(range(0,len(binary),size)):
            part=binary[start:start+size];name=f"weights-{i:02d}.bin"
            (temp/name).write_bytes(part)
            chunks.append(dict(file=name,bytes=len(part),offset=start,sha256=sha(part)))
        shutil.copyfile(tokenizer,temp/"tokenizer.json")
        manifest=dict(format="lumina10m-live-f32-v1",model="Own Lumina 10M",source_run=source_run,
                      config=CONFIG,parameters=PARAMS,dtype="float32-le",weights_bytes=len(binary),
                      weights_sha256=model_hash.hexdigest(),binary_sha256=sha(binary),
                      checkpoint_file_sha256=actual_checkpoint,tokenizer=dict(file="tokenizer.json",bytes=tokenizer.stat().st_size,sha256=th),
                      tensors=metadata,chunks=chunks)
        (temp/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        temp.replace(out)
    except BaseException:
        shutil.rmtree(temp,ignore_errors=True);raise
    print(json.dumps({k:v for k,v in manifest.items() if k not in ("tensors","chunks")}|{"chunk_count":len(chunks)},ensure_ascii=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True);p.add_argument("--tokenizer",required=True);p.add_argument("--out",required=True)
    p.add_argument("--checkpoint-sha256",required=True);p.add_argument("--weights-sha256",required=True)
    p.add_argument("--source-run",required=True,type=int);p.add_argument("--chunk-mib",type=int,default=4)
    a=p.parse_args();export(a.checkpoint,a.tokenizer,a.out,a.checkpoint_sha256,a.weights_sha256,a.source_run,a.chunk_mib)
