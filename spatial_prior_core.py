"""Fresh system comparison, no source access in sampling. K64 grid16 causal / grid32 block causal."""
import hashlib,time,torch,numpy as np
from torch.nn import functional as F
import prior_core as p
import block_prior as b
from PIL import Image
PILOT=tuple(range(31701,31709));HELD=tuple(range(31721,31729))
ARMS=('A16','B32')
def models(seed=421):
 torch.manual_seed(seed);a=p.Prior()
 torch.manual_seed(seed);z=b.Prior()
 return {'A16':a,'B32':z}
def plan(n):
 if not 0<=n<1000:raise ValueError('step')
 g=torch.Generator().manual_seed(8181+n*100003);u=torch.rand(4,generator=g,dtype=torch.float64);flip=torch.rand(4,generator=g)<.5
 return tuple((u*128).floor().long().tolist()),tuple(bool(x) for x in flip),hashlib.sha256(u.numpy().tobytes()+flip.numpy().tobytes()).hexdigest()
def logits(m,arm,grid):
 n=len(grid);labels=torch.zeros(n,dtype=torch.long)
 if arm=='A16':
  t=grid.reshape(n,256);seq,t=p.teacher(t,labels);return m(seq)[:,1:],t
 if arm=='B32':
  t=b.group(grid);return m(t,labels),t
 raise ValueError('arm')
def nll(m,arm,grid):
 z,t=logits(m,arm,grid);return F.cross_entropy(z.reshape(-1,64),t.reshape(-1))
def update(m,arm,opt,grid):
 m.train();t=time.perf_counter();opt.zero_grad(set_to_none=True);l=nll(m,arm,grid)
 if not torch.isfinite(l):raise ValueError('nonfinite loss')
 l.backward();g=torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);assert float(g)>0;opt.step()
 return {'nll':float(l.detach()),'optimizer_seconds':time.perf_counter()-t,'grad_norm':float(g)}
@torch.inference_mode()
def sample(m,arm,seeds,steps=256):
 # Individual runs ensure exact seed/batch/order invariance; no source argument.
 if not seeds or not 1<=steps<=256 or len(set(seeds))!=len(seeds):raise ValueError('sample args')
 m.eval()
 if arm=='A16':return torch.cat([p.sample(m,[0],[s],steps) for s in seeds]).reshape(len(seeds),-1)
 if arm=='B32':return torch.cat([m.sample(torch.zeros(1,dtype=torch.long),seed=s,blocks=steps) for s in seeds])
 raise ValueError('arm')
def native(arm,codes):
 if arm=='A16':return codes.reshape(-1,16,16)
 if arm=='B32':return b.ungroup(codes)
 raise ValueError('arm')
def baselines(train,dev):
 # Native row-major independent train-only Laplace-smoothed counts. Not cross-codec comparability.
 t=train.flatten(1);d=dev.flatten(1);one=F.one_hot(t,num_classes=64).double();counts=one.sum(0)+.5
 pos=counts/counts.sum(-1,keepdim=True);uni=one.sum((0,1))+.5;uni=uni/uni.sum()
 return {'position_nll':float(-pos[None].expand(len(d),-1,-1).gather(-1,d[...,None]).log().mean()),'unigram_nll':float(-uni[d].log().mean())}
def dhash(img):
 x=np.asarray(img.convert('L').resize((9,8),Image.Resampling.LANCZOS));return (x[:,1:]>x[:,:-1]).reshape(-1)
def nearest(grid,train_grids,img,train_rgb,train_dh):
 if tuple(grid.shape)!=tuple(train_grids.shape[1:]) or len(train_rgb)!=len(train_dh):raise ValueError('reference shape')
 h=int((train_grids!=grid).flatten(1).sum(1).min());arr=np.array(img,dtype=np.int16)
 rgb=min(float(np.abs(arr-x).mean()) for x in train_rgb);d=min(int(np.count_nonzero(dhash(img)!=x)) for x in train_dh)
 return {'nearest_grid_hamming':h,'nearest_grid_hamming_fraction':h/grid.numel(),'nearest_rgb_mae_0_255':rgb,'nearest_dhash_distance':d,'exact_grid_copy':h==0,'exact_rgb_copy':rgb==0,'near_copy_gate_fail':h==0 or rgb==0 or d<=4}
