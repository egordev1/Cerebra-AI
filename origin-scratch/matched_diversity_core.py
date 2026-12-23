"""Fresh same-host dataset-only A/B; no archived model as comparator."""
import hashlib,torch
import scratch_core as c
import diversity_core as f
PILOT=tuple(range(31201,31209));FINAL=tuple(range(31221,31229))
def pair(n):
 a=c.plan_step(n,8181,12,8); b=a.copy()
 g=torch.Generator().manual_seed(f.NEW_INDEX_SEED+n*100003)
 b['indices']=torch.stack([torch.randint(0,24,(),generator=g),torch.randint(0,24,(),generator=g)])
 assert f.schedule_sha(a)==f.schedule_sha(b)
 return a,b
def components(pool,labels,q):
 v=f.prepare(pool,labels,q)
 def sha(t):return hashlib.sha256(t.detach().numpy().tobytes()).hexdigest()
 return dict(full=v['sha'],target=sha(v['target']),noisy=sha(v['noisy']),condition=sha(v['ids']))
