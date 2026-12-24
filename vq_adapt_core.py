"""Fresh matched A64/B128 codec adaptation from identical frozen original state."""
import copy,hashlib,time,torch
from torch.nn import functional as F
import vq_core as v
import scratch_core as c
import runner_io as rio
REGISTRY='e46e9fe102f2b7e0ebd27e018466acf02421e7475319f5264b17fcda618a60e1'
def pair_batch(n):
 if not 0<=n<800:raise ValueError('step')
 g=torch.Generator().manual_seed(8181+n*100003);u=torch.rand(4,generator=g,dtype=torch.float64);flip=torch.rand(4,generator=g)<.5
 h=hashlib.sha256(u.numpy().tobytes()+flip.numpy().tobytes()).hexdigest()
 return tuple((u*64).floor().long().tolist()),tuple((u*128).floor().long().tolist()),h
def common_flips(n):
 g=torch.Generator().manual_seed(8181+n*100003);torch.rand(4,generator=g,dtype=torch.float64);return tuple(bool(x) for x in torch.rand(4,generator=g)<.5)
def clones(weights):
 a=v.model(421);a.load_state_dict(weights,strict=True);b=copy.deepcopy(a)
 assert sum(x.numel() for x in a.parameters())==91763 and c.tensor_hash(a)==c.tensor_hash(b)
 return a,b
def update(model,opt,x):
 start=time.perf_counter();model.train();opt.zero_grad(set_to_none=True);o=model(x);loss=v.objective(o,x)
 if not torch.isfinite(loss):raise ValueError('nonfinite loss')
 loss.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
 if float(gn)<=0:raise ValueError('zero gradient')
 opt.step()
 return dict(loss=float(loss.detach()),recon_mae=float(F.l1_loss(o['pred'].detach(),x)),grad_norm=float(gn),optimizer_seconds=time.perf_counter()-start,input_sha256=hashlib.sha256(x.numpy().tobytes()).hexdigest())
def component_hashes(m):
 return {name:c.tensor_hash(getattr(m,name)) for name in ('encoder','codebook','decoder')}
def validate(m,old,older):
 if set(m)!={'rows','classes','a_train_ids','exclusion_gate'} or m['classes']!=['chair']:raise ValueError('schema')
 rows=m['rows'];gate=m['exclusion_gate'];a=[r for r in old if r['category']=='chair' and r['split']=='train'];dev=[r for r in old if r['category']=='chair' and r['split']=='dev']
 if len(rows)!=140 or len(a)!=64 or len(dev)!=12 or m['a_train_ids']!=sorted(r['id'] for r in a):raise ValueError('exact A64/B128/DEV12')
 if set(gate)!={'verified','registry_sha256','old_private_groups_excluded','new_final_groups_excluded','new_train_groups_excluded'} or gate['registry_sha256']!=REGISTRY or not all(gate[k] is True for k in ('verified','old_private_groups_excluded','new_final_groups_excluded','new_train_groups_excluded')):raise ValueError('offline exclusion')
 for r in rows:
  rio.check_row(r)
  if r['category']!='chair' or not rio.spin_path_allowed(r['allowed_path']) or r.get('normalization')!='aspect_pad_114_v1':raise ValueError('chair ABO only')
 by={r['id']:r for r in rows}
 if any(by.get(r['id'])!=r for r in a+dev):raise ValueError('old train/DEV changed')
 train=[r for r in rows if r['split']=='train']
 if len(train)!=128 or sum(r['split']=='dev' for r in rows)!=12 or sum(r['source_bytes'] for r in train)>200*1024*1024:raise ValueError('train cap/count')
 new=[r for r in train if r['id'] not in m['a_train_ids']]
 for k in ('id','group','source_sha256','normalized_sha256','source_url'):
  if len({r[k] for r in rows})!=140 or {r[k] for r in new}&{r[k] for r in old+older}:raise ValueError('duplicate/old overlap '+k)
 return sorted(train,key=lambda r:r['id'])
