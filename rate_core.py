"""Own K64/K256 rate+capacity comparison, deterministic train-only append initialization."""
import copy,hashlib,time,torch
from torch import nn
from torch.nn import functional as F
import vq_core as v
import scratch_core as c
import vq_adapt_core as ac
K0=64;K1=256;D=16;GRID=(16,16);EXTRA=192
@torch.inference_mode()
def new_vectors(points,old,max_candidates=8192,iterations=25):
 if points.ndim!=2 or tuple(old.shape)!=(K0,D) or points.shape[1]!=D or len(points)<EXTRA or not EXTRA<=max_candidates<=8192 or not 1<=iterations<=25:raise ValueError('append shape/budget')
 if not torch.isfinite(points).all() or not torch.isfinite(old).all():raise ValueError('nonfinite latent')
 # Exact existing-codebook quantization error: select top training residuals in stable row order.
 errors=[]
 for z in points.split(4096):
  dist=(z.square().sum(1,keepdim=True)+old.square().sum(1)[None]-2*z@old.T).clamp_min(0)
  errors.append(dist.min(1).values)
 err=torch.cat(errors);order=torch.argsort(err,descending=True,stable=True)[:min(max_candidates,len(points))]
 selected=points[order];extra=v.kmeans(selected,k=EXTRA,seed=771,iterations=iterations)
 if tuple(extra.shape)!=(EXTRA,D) or not torch.isfinite(extra).all():raise ValueError('append invalid')
 if torch.unique(torch.cat((old,extra)),dim=0).shape[0]!=K1:raise ValueError('duplicate append vectors')
 stats=dict(train_latents=len(points),error_candidates=len(selected),mean_quantization_error=float(err.mean()),selected_mean_quantization_error=float(err[order].mean()),selected_min_quantization_error=float(err[order].min()),seed=771,kmeans_iterations=iterations,appended_sha256=hashlib.sha256(extra.numpy().tobytes()).hexdigest())
 return extra,stats
@torch.inference_mode()
def train_append(base,pool):
 if tuple(pool.shape)!=(128,3,64,64):raise ValueError('train-only128 pool')
 points=torch.cat([base.encoder(x).permute(0,2,3,1).reshape(-1,D) for x in pool.split(4)])
 return new_vectors(points,base.codebook.weight.detach())
def clones(base,extra):
 if tuple(extra.shape)!=(EXTRA,D) or tuple(base.codebook.weight.shape)!=(K0,D):raise ValueError('codebook shape')
 a=copy.deepcopy(base).requires_grad_(True);b=copy.deepcopy(base).requires_grad_(True)
 b.codebook=nn.Embedding(K1,D)
 with torch.no_grad():b.codebook.weight.copy_(torch.cat((base.codebook.weight.detach(),extra)))
 assert torch.equal(a.codebook.weight,b.codebook.weight[:K0])
 assert c.tensor_hash(a)==c.tensor_hash(base) and c.tensor_hash(a.encoder)==c.tensor_hash(b.encoder) and c.tensor_hash(a.decoder)==c.tensor_hash(b.decoder)
 assert sum(p.numel() for p in a.parameters())==91763 and sum(p.numel() for p in b.parameters())==94835
 return a,b
@torch.inference_mode()
def fit_palette256(pool):
 if tuple(pool.shape)!=(128,3,64,64):raise ValueError('train-only128 pool')
 pts=F.avg_pool2d(pool,4).permute(0,2,3,1).reshape(-1,3)
 pal=v.kmeans(pts,k=K1,seed=73,iterations=25)
 assert tuple(pal.shape)==(K1,3) and torch.isfinite(pal).all() and (pal>=0).all() and (pal<=1).all()
 return pal
def plan(n):
 if not 0<=n<800:raise ValueError('step')
 g=torch.Generator().manual_seed(8181+n*100003);u=torch.rand(4,generator=g,dtype=torch.float64);flip=torch.rand(4,generator=g)<.5
 h=hashlib.sha256(u.numpy().tobytes()+flip.numpy().tobytes()).hexdigest()
 return tuple((u*128).floor().long().tolist()),tuple(bool(x) for x in flip),h
def update(model,opt,x):
 start=time.perf_counter();model.train();opt.zero_grad(set_to_none=True);o=model(x);loss=v.objective(o,x)
 if not torch.isfinite(loss):raise ValueError('nonfinite loss')
 loss.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
 if float(gn)<=0:raise ValueError('zero gradient')
 opt.step()
 return dict(loss=float(loss.detach()),recon_mae=float(F.l1_loss(o['pred'].detach(),x)),grad_norm=float(gn),optimizer_seconds=time.perf_counter()-start)
def occupancy_rate(ids,k):
 if k not in (64,256) or ids.numel()==0 or int(ids.min())<0 or int(ids.max())>=k:raise ValueError('code range')
 counts=torch.bincount(ids.reshape(-1),minlength=k);p=counts.double()/counts.sum()
 z=p[p>0];h=float(-(z*z.log()).sum())
 out=dict(K=k,active=int((counts>0).sum()),largest_fraction=float(p.max()),entropy_nats=h,perplexity=float(torch.exp(torch.tensor(h,dtype=torch.float64))))
 if k==256:out.update(new_active=int((counts[64:]>0).sum()),new_mass=float(p[64:].sum()))
 return out
def occupancy_pass(o):
 return o['K']==256 and o['active']>=128 and o['largest_fraction']<=.25 and o['new_active']>=64 and o['new_mass']>=.20
