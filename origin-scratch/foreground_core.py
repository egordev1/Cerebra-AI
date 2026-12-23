"""One-variable target-only foreground weighted x0; no inference conditioning."""
import hashlib,time,torch
from torch.nn import functional as F
import scratch_core as c
def weights(target):
 rgb=((target.detach()+1)/2).clamp(0,1)
 m=F.max_pool2d(((.95-rgb.min(1,keepdim=True).values)/.15).clamp(0,1),3,1,1)
 coverage=m.mean((1,2,3));f=coverage[:,None,None,None].clamp(.05,.5)
 w=(.5*m/f+.5*(1-m)/(1-f)).clamp(.5,8);w=w/w.mean((1,2,3),keepdim=True).clamp_min(1e-8)
 if not torch.isfinite(w).all():raise ValueError('nonfinite foreground weights')
 return w,m,coverage
def loss(pred,target):return (weights(target)[0]*(pred-target).abs()).mean()
def prepare(pool,labels,plan):
 target=torch.stack([pool[i][int(plan['indices'][i])] for i in range(2)])
 target=torch.stack([target[i].flip(2) if bool(plan['flips'][i]) else target[i] for i in range(2)])
 t=plan['timesteps'];bar=c.schedule();a=bar[t,None,None,None];noisy=a.sqrt()*target+(1-a).sqrt()*plan['noise'];ids=labels.clone();ids[plan['drop']]=0
 h=hashlib.sha256()
 for v in (target,t,noisy,ids):h.update(v.detach().numpy().tobytes())
 return dict(target=target,t=t,noisy=noisy,ids=ids,sha=h.hexdigest())
def update(model,opt,pool,labels,plan,expected_input_sha):
 q=prepare(pool,labels,plan)
 if q['sha']!=expected_input_sha:raise ValueError('archived A input SHA mismatch before B update')
 start=time.perf_counter();model.train();opt.zero_grad(set_to_none=True);pred=model(q['noisy'],q['t'],q['ids']);target=q['target'];w,m,coverage=weights(target);obj=(w*(pred-target).abs()).mean()
 if not torch.isfinite(obj):raise ValueError('nonfinite loss')
 obj.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
 if float(gn)<=0:raise ValueError('zero gradient')
 opt.step()
 return dict(input_sha256=q['sha'],loss=float(obj.detach()),plain_mae=float(F.l1_loss(pred.detach(),target)),grad_norm=float(gn),optimizer_seconds=time.perf_counter()-start,mask_coverage=coverage.tolist(),fg_weight_mass=(w*m).mean((1,2,3)).tolist(),blank_target_count=int((coverage==0).sum()))
def diagnostic(pred,target):
 _,m,cov=weights(target);e=(pred-target).abs().mean(1,keepdim=True)
 def group(w):
  mass=float(w.sum())
  return None if mass<1e-8 else float((e*w).sum()/w.sum())
 return dict(mae=float(e.mean()),fg_mae=group(m),bg_mae=group(1-m),coverage=float(cov.mean()))
def verify_control(report,initial,checkpoint,digest,decoder):
 import re
 ck=report.get('checkpoint',{});tr=report.get('training',{});sh=report.get('shared_inputs',{})
 if report.get('schema')!='synthesis-uria-origin-turntable-control-v1' or report.get('run_id')!=51438946762 or ck.get('steps')!=600 or ck.get('arm')!='A' or ck.get('classes')!=['chair','lamp'] or tr.get('complete_fixed600') is not True or ck.get('initial_tensor_hash')!=initial or ck.get('sha256')!=checkpoint or ck.get('decoder_file_sha256')!=decoder or ck.get('decoder_unchanged') is not True:raise ValueError('archived A provenance')
 hashes=sh.get('sha256_by_update',[])
 if sh.get('count')!=600 or len(hashes)!=600 or sh.get('all_equal_between_original_arms') is not True or any(not isinstance(h,str) or not re.fullmatch(r'[0-9a-f]{64}',h) for h in hashes):raise ValueError('archived paired input hashes')
 actual=hashlib.sha256(('\n'.join(hashes)+'\n').encode()).hexdigest()
 if actual!=digest or sh.get('ordered_newline_sha256')!=digest:raise ValueError('ordered input digest')
 return hashes
