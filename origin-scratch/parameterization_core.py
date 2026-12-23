"""One-variable x0 vs velocity parameterization, identical linear heads/MSE."""
import copy,hashlib,time,torch
from torch.nn import functional as F
import scratch_core as c
from uria_latent_model import LatentUria
class LinearRGB64(c.RGB64Uria):
 def forward(self,x,t,ids):return LatentUria.forward(self,x,t,ids)
def models(seed):
 torch.manual_seed(seed);a=LinearRGB64();b=copy.deepcopy(a)
 assert sum(p.numel() for p in a.parameters())==1812563 and c.tensor_hash(a)==c.tensor_hash(b)
 return a,b
def forward_pair(x0,eps,a):return a.sqrt()*x0+(1-a).sqrt()*eps,a.sqrt()*eps-(1-a).sqrt()*x0
def v_inverse(xt,v,a):return a.sqrt()*xt-(1-a).sqrt()*v,(1-a).sqrt()*xt+a.sqrt()*v
def to_x0(xt,pred,a,arm):
 if arm=='A':return pred
 if arm=='B':return v_inverse(xt,pred,a)[0]
 raise ValueError('arm')
def ddim(xt,pred,a,prev,arm):
 x0=to_x0(xt,pred,a,arm).clamp(-1,1)
 eps=(xt-a.sqrt()*x0)/(1-a).sqrt().clamp(min=1e-8)
 return prev.sqrt()*x0+(1-prev).sqrt()*eps
def sha(x):return hashlib.sha256(x.detach().numpy().tobytes()).hexdigest()
def prepare(pool,labels,q):
 x0=torch.stack([pool[i][int(q['indices'][i])] for i in range(2)])
 x0=torch.stack([x0[i].flip(2) if bool(q['flips'][i]) else x0[i] for i in range(2)])
 t=q['timesteps'];abar=c.schedule()[t,None,None,None];xt,v=forward_pair(x0,q['noise'],abar)
 ids=labels.clone();ids[q['drop']]=0
 h=hashlib.sha256()
 for z in (x0,t,xt,ids):h.update(z.detach().numpy().tobytes())
 return dict(x0=x0,target_A=x0,target_B=v,t=t,xt=xt,ids=ids,abar=abar,input_hash=h.hexdigest())
def update(model,opt,z,arm):
 target=z['target_'+arm];start=time.perf_counter();model.train();opt.zero_grad(set_to_none=True)
 pred=model(z['xt'],z['t'],z['ids']);loss=F.mse_loss(pred,target)
 if not torch.isfinite(loss):raise ValueError('nonfinite loss')
 loss.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
 if float(gn)<=0:raise ValueError('zero gradient')
 opt.step()
 x0=to_x0(z['xt'],pred.detach(),z['abar'],arm).clamp(-1,1)
 return dict(input_sha256=z['input_hash'],target_sha256=sha(target),native_mse=float(loss.detach()),x0_mae=float(F.l1_loss(x0,z['x0'])),grad_norm=float(gn),optimizer_seconds=time.perf_counter()-start)
@torch.inference_mode()
def sample(model,decoder,prompt,seed,arm,steps=32):
 if not 2<=steps<=1000:raise ValueError('steps')
 model.eval();l=c.tokenize(prompt)[None];x=torch.randn(1,3,64,64,generator=torch.Generator().manual_seed(seed));bar=c.schedule();ts=torch.linspace(999,0,steps).round().long().tolist()
 for i,t in enumerate(ts):
  a=bar[t];prev=bar[ts[i+1]] if i+1<len(ts) else x.new_tensor(1);ti=torch.full((1,),t)
  u,y=model(torch.cat([x,x]),torch.cat([ti,ti]),torch.cat([torch.zeros_like(l),l])).chunk(2)
  x=ddim(x,u+2*(y-u),a,prev,arm)
  if not torch.isfinite(x).all():raise ValueError('bad sample')
 return decoder.decode(F.pixel_unshuffle(((x.clamp(-1,1)+1)/2),2))
