"""Fresh matched A24/B64 chair causal priors; data pool is the only intended change."""
import copy,hashlib,time,torch
from torch.nn import functional as F
import prior_core as p
import scratch_core as c
import runner_io as rio
PILOT=tuple(range(31501,31509));HELD=tuple(range(31521,31529))
REGISTRY='bf9a3d1ae7dc7150f2e8736e8e7c37a7496bdd3fb203a78f45fd6c2ade6152a5'
def pair_batch(n):
 if not 0<=n<1000:raise ValueError('step')
 u=torch.rand(4,generator=torch.Generator().manual_seed(8181+n*100003),dtype=torch.float64)
 return tuple((u*24).floor().long().tolist()),tuple((u*64).floor().long().tolist()),hashlib.sha256(u.numpy().tobytes()).hexdigest()
def models(seed):
 a=p.model(seed);b=copy.deepcopy(a);assert c.tensor_hash(a)==c.tensor_hash(b);return a,b
def update(model,opt,seq,target):
 start=time.perf_counter();model.train();opt.zero_grad(set_to_none=True);pred=model(seq)[:,1:];loss=F.cross_entropy(pred.reshape(-1,64),target.reshape(-1))
 if not torch.isfinite(loss):raise ValueError('nonfinite loss')
 loss.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
 if float(gn)<=0:raise ValueError('zero gradient')
 opt.step()
 h=hashlib.sha256(seq.numpy().tobytes()+target.numpy().tobytes()).hexdigest()
 return dict(nll=float(loss.detach()),grad_norm=float(gn),optimizer_seconds=time.perf_counter()-start,input_sha256=h)
def output_key(arm,seed,sha,hamming,mae,dh):
 return dict(arm=arm,seed=seed,file=f'{arm}-{seed}.png',sha256=sha,nearest_train_grid_hamming=hamming,nearest_train_rgb128_mae=mae,nearest_train_dhash_hamming=dh,exact_train_grid_copy=hamming==0,exact_train_rgb128_copy=mae==0)
def validate(m,old,dev):
 if set(m)!={'rows','classes','a_train_ids','exclusion_gate'} or m['classes']!=['chair']:raise ValueError('manifest schema')
 rows=m['rows'];gate=m['exclusion_gate'];a=[r for r in old if r['category']=='chair' and r['split']=='train']
 if len(rows)!=76 or len(a)!=24 or m['a_train_ids']!=sorted(r['id'] for r in a):raise ValueError('A24/B64 manifest')
 if set(gate)!={'verified','registry_sha256','old_private_groups_excluded','new_final_groups_excluded','new_train_groups_excluded'} or gate['registry_sha256']!=REGISTRY or not all(gate[k] is True for k in ('verified','old_private_groups_excluded','new_final_groups_excluded','new_train_groups_excluded')):raise ValueError('offline exclusion gate')
 if any(r['category']!='chair' or not rio.spin_path_allowed(r['allowed_path']) or r.get('normalization')!='aspect_pad_114_v1' for r in rows):raise ValueError('chair ABO only')
 for r in rows:rio.check_row(r)
 if sum(r['source_bytes'] for r in rows)>200*1024*1024:raise ValueError('source cap')
 by={r['id']:r for r in rows}
 if any(by.get(r['id'])!=r for r in a+dev):raise ValueError('old train or new DEV row changed')
 if sum(r['split']=='train' for r in rows)!=64 or sum(r['split']=='dev' for r in rows)!=12 or len(dev)!=12:raise ValueError('64 train/12 dev')
 new=[r for r in rows if r['id'] not in m['a_train_ids']]
 for k in ('id','group','source_sha256','normalized_sha256','source_url'):
  if len({r[k] for r in rows})!=76 or {r[k] for r in new}&{r[k] for r in old}:raise ValueError('duplicate/old overlap '+k)
 return True
