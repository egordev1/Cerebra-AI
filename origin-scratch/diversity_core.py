"""Dataset-pool-only comparison. New B uses exact old noise/flip/drop/t schedule."""
import hashlib,torch
from torch.nn import functional as F
import scratch_core as c
OLD_N=(12,8);OLD_SEED=8181;NEW_INDEX_SEED=121901
def schedule_sha(q):
 h=hashlib.sha256()
 for k in ('flips','timesteps','noise','drop'):
  v=q[k];h.update(k.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.detach().numpy().tobytes())
 return h.hexdigest()
def new_plan(n,n_a,n_b):
 if min(n_a,n_b)<24:raise ValueError('expanded per-class pool below24')
 q=c.plan_step(n,OLD_SEED,*OLD_N)
 g=torch.Generator().manual_seed(NEW_INDEX_SEED+n*100003)
 q['indices']=torch.stack([torch.randint(0,n_a,(),generator=g),torch.randint(0,n_b,(),generator=g)])
 assert_schedule(n,q);return q
def assert_schedule(n,q):
 old=c.plan_step(n,OLD_SEED,*OLD_N)
 if schedule_sha(q)!=schedule_sha(old):raise ValueError('old noise/t/flip/drop schedule mismatch')
 return schedule_sha(q)
def full_old_schedule_digest():
 h=hashlib.sha256()
 for n in range(600):h.update((schedule_sha(c.plan_step(n,OLD_SEED,*OLD_N))+'\n').encode())
 return h.hexdigest()
def plain_loss(pred,target):return F.l1_loss(pred,target)
def validate_expansion(old,new,final):
 if len(new)!=64 or len({r['group'] for r in new})!=64 or len({r['id'] for r in new})!=64:raise ValueError('exact 64 independent rows')
 by={r['id']:r for r in new}
 if any(by.get(r['id'])!=r for r in old):raise ValueError('prior public train/dev rows changed or missing')
 for cl in ('chair','lamp'):
  for sp,n in [('train',24),('dev',8)]:
   if sum(r['category']==cl and r['split']==sp for r in new)!=n:raise ValueError('exact expanded split count')
 if set(final)!={'group_counts','registry_sha256','verified'} or final['verified'] is not True or set(final['group_counts'])!={'chair','lamp'} or any(final['group_counts'][cl]<8 for cl in ('chair','lamp')):raise ValueError('new independently verified final reserve below8/class')
 return True

def prepare(pool,labels,plan):
 target=torch.stack([pool[i][int(plan['indices'][i])] for i in range(2)])
 target=torch.stack([target[i].flip(2) if bool(plan['flips'][i]) else target[i] for i in range(2)])
 t=plan['timesteps'];bar=c.schedule();a=bar[t,None,None,None];noisy=a.sqrt()*target+(1-a).sqrt()*plan['noise'];ids=labels.clone();ids[plan['drop']]=0
 h=hashlib.sha256()
 for v in (target,t,noisy,ids):h.update(v.detach().numpy().tobytes())
 return dict(target=target,t=t,noisy=noisy,ids=ids,sha=h.hexdigest())

def verify_control(report,initial,checkpoint,digest,decoder):
 import re
 ck=report.get('checkpoint',{});tr=report.get('training',{});sh=report.get('shared_inputs',{})
 if report.get('schema')!='synthesis-uria-origin-turntable-control-v1' or report.get('run_id')!=51438946762 or ck.get('steps')!=600 or ck.get('arm')!='A' or ck.get('classes')!=['chair','lamp'] or tr.get('complete_fixed600') is not True or ck.get('initial_tensor_hash')!=initial or ck.get('sha256')!=checkpoint or ck.get('decoder_file_sha256')!=decoder or ck.get('decoder_unchanged') is not True:raise ValueError('archived A provenance')
 hashes=sh.get('sha256_by_update',[])
 if sh.get('count')!=600 or len(hashes)!=600 or sh.get('all_equal_between_original_arms') is not True or any(not isinstance(h,str) or not re.fullmatch(r'[0-9a-f]{64}',h) for h in hashes):raise ValueError('archived paired input hashes')
 actual=hashlib.sha256(('\n'.join(hashes)+'\n').encode()).hexdigest()
 if actual!=digest or sh.get('ordered_newline_sha256')!=digest:raise ValueError('ordered input digest')
 return hashes
