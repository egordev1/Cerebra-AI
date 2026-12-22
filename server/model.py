"""NumPy inference for Cerebra's own Synthesis Lumina transformer."""
import hashlib
import math
import os
import time
from pathlib import Path
import numpy as np

WIDTH, LAYERS, HEADS, CONTEXT, VOCAB = 192, 6, 6, 1024, 260
PAD, USER, BOT, END = 256, 257, 258, 259
HEAD_DIM = WIDTH // HEADS
MAX_OUTPUT = 256
MAX_PROMPT = 512

def expected_shapes():
    w=WIDTH
    result={"embed.weight":(VOCAB,w),"pos.weight":(CONTEXT,w),"head.weight":(VOCAB,w),
            f"blocks.{LAYERS}.weight":(w,),f"blocks.{LAYERS}.bias":(w,)}
    for i in range(LAYERS):
        p=f"blocks.{i}."
        for name,shape in {
            "norm.weight":(w,), "norm.bias":(w,),
            "qkv.weight":(3*w,w), "qkv.bias":(3*w,),
            "proj.weight":(w,w), "proj.bias":(w,),
            "ff.0.weight":(w,), "ff.0.bias":(w,),
            "ff.1.weight":(4*w,w), "ff.1.bias":(4*w,),
            "ff.3.weight":(w,4*w), "ff.3.bias":(w,),
        }.items(): result[p+name]=shape
    return result

def load_weights(path, sha256):
    p=Path(path)
    if not p.is_file() or p.stat().st_size>64*1024*1024: raise ValueError("Invalid snapshot")
    if len(sha256)!=64 or any(c not in "0123456789abcdef" for c in sha256): raise ValueError("Expected immutable SHA256")
    with p.open("rb") as f: digest=hashlib.file_digest(f,"sha256").hexdigest()
    if digest!=sha256: raise ValueError("Snapshot checksum mismatch")
    with np.load(p,allow_pickle=False) as archive:
        shapes=expected_shapes()
        if set(archive.files)!=set(shapes) or len(archive.files)!=len(shapes): raise ValueError("Invalid weight names")
        out={}
        for name,shape in shapes.items():
            a=archive[name]
            if a.shape!=shape or a.dtype!=np.dtype("float32") or not np.isfinite(a).all(): raise ValueError("Invalid weight tensor")
            a=np.ascontiguousarray(a)
            a.setflags(write=False)
            out[name]=a
    return out

def layernorm(x, weight, bias):
    centered=x-x.mean(axis=-1,keepdims=True)
    return centered/np.sqrt((centered*centered).mean(axis=-1,keepdims=True)+np.float32(1e-5))*weight+bias

def gelu(x):
    # Exact erf GELU (same formula as torch.nn.GELU(approximate='none')).
    erf=np.fromiter((math.erf(float(v)*0.7071067811865476) for v in x.flat),np.float32,count=x.size).reshape(x.shape)
    return np.float32(.5)*x*(np.float32(1)+erf)

def softmax(x):
    z=np.exp(x-x.max(axis=-1,keepdims=True))
    return z/z.sum(axis=-1,keepdims=True)

class Lumina:
    def __init__(self, weights): self.w=weights
    def new_state(self):
        return {"pos":0,"k":np.empty((LAYERS,HEADS,CONTEXT,HEAD_DIM),np.float32),
                "v":np.empty((LAYERS,HEADS,CONTEXT,HEAD_DIM),np.float32)}
    def forward(self, tokens, state):
        """Decode one or more successive tokens, caching K/V for every layer."""
        w=self.w; n=len(tokens); start=state["pos"]; stop=start+n
        if n<1 or stop>CONTEXT: raise ValueError("Context exceeded")
        x=w["embed.weight"][np.asarray(tokens,dtype=np.int32)]+w["pos.weight"][start:stop]
        scale=np.float32(1/math.sqrt(HEAD_DIM))
        mask=np.arange(stop)[None,:] > np.arange(start,stop)[:,None]
        for i in range(LAYERS):
            p=f"blocks.{i}."
            norm=layernorm(x,w[p+"norm.weight"],w[p+"norm.bias"])
            qkv=(norm@w[p+"qkv.weight"].T+w[p+"qkv.bias"]).reshape(n,3,HEADS,HEAD_DIM).transpose(1,2,0,3)
            q,k,v=qkv
            state["k"][i,:,start:stop,:]=k
            state["v"][i,:,start:stop,:]=v
            scores=(q@state["k"][i,:,:stop,:].transpose(0,2,1))*scale
            scores=np.where(mask[None,:,:],np.float32(-np.inf),scores)
            attn=(softmax(scores)@state["v"][i,:,:stop,:]).transpose(1,0,2).reshape(n,WIDTH)
            x=x+attn@w[p+"proj.weight"].T+w[p+"proj.bias"]
            z=layernorm(x,w[p+"ff.0.weight"],w[p+"ff.0.bias"])
            z=gelu(z@w[p+"ff.1.weight"].T+w[p+"ff.1.bias"])
            x=x+z@w[p+"ff.3.weight"].T+w[p+"ff.3.bias"]
        state["pos"]=stop
        x=layernorm(x,w[f"blocks.{LAYERS}.weight"],w[f"blocks.{LAYERS}.bias"])
        return x@w["head.weight"].T

    def reply(self,user,history,max_tokens=MAX_OUTPUT,timeout=70):
        seq=prompt(user)
        if len(seq)>MAX_PROMPT: raise ValueError("User query exceeds 510 UTF-8 bytes")
        max_tokens=max(1,min(MAX_OUTPUT,max_tokens))
        # Training prompt() lowercases and uses USER/BOT control tokens; preserve exact convention.
        history_tokens=[]
        for q,a in reversed(history[-3:]):
            pair=prompt(q)+list(a.encode("utf-8"))+[END]
            if len(pair)+len(history_tokens)+len(seq)>MAX_PROMPT: break
            history_tokens=pair+history_tokens
        seq=history_tokens+seq
        state=self.new_state()
        deadline=time.monotonic()+timeout
        logits=None
        for start in range(0,len(seq),64):
            if time.monotonic()>=deadline: return "", "timeout"
            logits=self.forward(seq[start:start+64],state)[-1]
        generated=[]
        finish="length"
        for _ in range(max_tokens):
            if time.monotonic()>=deadline: finish="timeout"; break
            token=int(np.argmax(logits))
            if token>=256: finish="stop"; break
            generated.append(token)
            if len(generated)<max_tokens: logits=self.forward([token],state)[-1]
        # Never pass invalid/incomplete UTF-8 bytes as unbounded model output.
        return bytes(generated).decode("utf-8",errors="replace"),finish

def prompt(q):
    return [USER,*q.strip().lower().encode("utf-8"),BOT]
