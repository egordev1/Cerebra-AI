"""Fresh masked bidirectional vs causal prior, common architecture and matched loss sites."""
import copy,hashlib,time,torch
from torch import nn
from torch.nn import functional as F
import scratch_core as c
K=64;W=96;HEADS=4;LAYERS=3;N=256;BOS=66;MASK=67
PILOT=tuple(range(31601,31609));HELD=tuple(range(31621,31629))
class Block(nn.Module):
 def __init__(self):
  super().__init__();self.n1=nn.LayerNorm(W);self.qkv=nn.Linear(W,3*W);self.proj=nn.Linear(W,W);self.n2=nn.LayerNorm(W);self.ff=nn.Sequential(nn.Linear(W,4*W),nn.GELU(),nn.Linear(4*W,W))
 def forward(self,x,causal):
  b,n,_=x.shape;q,k,v=self.qkv(self.n1(x)).reshape(b,n,3,HEADS,W//HEADS).permute(2,0,3,1,4).unbind(0)
  h=F.scaled_dot_product_attention(q,k,v,dropout_p=0.,is_causal=causal).transpose(1,2).reshape(b,n,W);x=x+self.proj(h);return x+self.ff(self.n2(x))
class Prior(nn.Module):
 def __init__(self,causal):
  super().__init__();self.causal=causal;self.embed=nn.Embedding(K+4,W);self.pos=nn.Embedding(N+2,W);self.blocks=nn.ModuleList([Block() for _ in range(LAYERS)]);self.head=nn.Sequential(nn.LayerNorm(W),nn.Linear(W,K))
 def forward(self,seq):
  if seq.ndim!=2 or seq.shape[1]>N+2:raise ValueError('bad sequence')
  x=self.embed(seq)+self.pos(torch.arange(seq.shape[1]))[None]
  for block in self.blocks:x=block(x,self.causal)
  return self.head(x)
def models(seed):
 torch.manual_seed(seed);a=Prior(True);b=copy.deepcopy(a);b.causal=False
 assert c.tensor_hash(a)==c.tensor_hash(b);return a,b
def plan(n):
 if not 0<=n<1000:raise ValueError('step')
 u=torch.rand(4,generator=torch.Generator().manual_seed(8181+n*100003),dtype=torch.float64);idx=tuple((u*64).floor().long().tolist())
 g=torch.Generator().manual_seed(18181+n*100003);counts=torch.tensor([64,128,192,256])[torch.randperm(4,generator=g)]
 mask=torch.zeros(4,N,dtype=torch.bool)
 for i,count in enumerate(counts):mask[i,torch.randperm(N,generator=g)[:int(count)]]=True
 h=hashlib.sha256(u.numpy().tobytes()+mask.numpy().tobytes()).hexdigest();return idx,mask,h
def inputs(codes,mask):
 if codes.ndim!=2 or codes.shape[1]!=N or codes.dtype!=torch.long or mask.shape!=codes.shape or mask.dtype!=torch.bool or not ((codes>=0)&(codes<K)).all() or not mask.any():raise ValueError('invalid grids/mask')
 pref=torch.tensor([[K,BOS]]).expand(len(codes),-1)
 return torch.cat([pref,codes[:,:-1]],1),torch.cat([pref,codes.masked_fill(mask,MASK)],1)
def loss_sites(logits,mask,arm):
 if arm not in ('A','B'):raise ValueError('arm')
 out=logits[:,1:] if arm=='A' else logits[:,2:]
 if out.shape[:2]!=mask.shape:raise ValueError('alignment')
 return out[mask]
def update(model,opt,seq,target,mask,arm):
 start=time.perf_counter();model.train();opt.zero_grad(set_to_none=True);pred=loss_sites(model(seq),mask,arm);truth=target[mask];loss=F.cross_entropy(pred,truth)
 if not torch.isfinite(loss):raise ValueError('nonfinite loss')
 loss.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
 if float(gn)<=0:raise ValueError('zero gradient')
 opt.step()
 h=lambda x:hashlib.sha256(x.numpy().tobytes()).hexdigest()
 return dict(nll=float(loss.detach()),grad_norm=float(gn),optimizer_seconds=time.perf_counter()-start,target_count=int(mask.sum()),target_sha256=h(truth),mask_sha256=h(mask),input_sha256=h(seq))
@torch.inference_mode()
def sample_causal(m,seeds,steps=N):
 if not 1<=steps<=N or not seeds:raise ValueError('sample args')
 m.eval();seq=torch.tensor([[K,BOS] for _ in seeds]);gens=[torch.Generator().manual_seed(s) for s in seeds]
 for _ in range(steps):
  prob=m(seq)[:,-1].softmax(-1);assert torch.isfinite(prob).all()
  nxt=torch.stack([torch.multinomial(prob[i],1,generator=g) for i,g in enumerate(gens)]);seq=torch.cat([seq,nxt],1)
 return seq[:,2:]
@torch.inference_mode()
def sample_masked(m,seeds,return_trace=False):
 if not seeds:raise ValueError('sample args')
 m.eval();pref=torch.tensor([[K,BOS] for _ in seeds]);codes=torch.full((len(seeds),N),MASK,dtype=torch.long);gens=[torch.Generator().manual_seed(s) for s in seeds];trace=[codes.clone()] if return_trace else []
 for round_no in range(1,9):
  prob=m(torch.cat([pref,codes],1))[:,2:].softmax(-1);assert torch.isfinite(prob).all()
  for i,g in enumerate(gens):
   unknown=torch.where(codes[i]==MASK)[0];assert len(unknown)==N-(round_no-1)*32
   pu=prob[i,unknown];sample=torch.multinomial(pu,1,generator=g).squeeze(1);conf=pu.gather(1,sample[:,None]).squeeze(1)
   # unknown is ascending position; stable descending confidence preserves position ties.
   best=torch.argsort(conf,descending=True,stable=True)[:32];codes[i,unknown[best]]=sample[best]
  assert ((codes!=MASK).sum(1)==round_no*32).all()
  if return_trace:trace.append(codes.clone())
 assert ((codes>=0)&(codes<K)).all();return (codes,trace) if return_trace else codes
