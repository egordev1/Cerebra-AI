"""Read-only input provenance diagnostic. No optimizer, no model inference, no source output."""
import argparse,pathlib,json,hashlib,platform,torch,numpy as np
from PIL import Image
from torch.nn import functional as F
import scratch_core as c
import diversity_core as d
import runner_io as rio
OLD_MANIFEST='8f52d51ad1462a5de10823d2b0abf286afa1a6499a0868b7044ebf0e9a071db4'
CONTROL_REPORT='03f70b54d4a17c8e0f5a7fe8883ec57d98a0e2ec7e6b147cf5d65c47da33c7a2'
INITIAL='e04c39843b4dffd8b721ab1274101814029057d1ffcb54b2a0fe5e4d4ee917b9'
CONTROL='a684759ca4b77cbcce4a4177666b30dcf1da07104d154c4c4682c30793360863'
INPUT_DIGEST='c96cc974a5e74582d289d40f2de70be5803ce362f5c96acca74e094de793ab85'
DECODER='359e285e680318ed7d084399f36cf7afb90593bfc013e6998e72d1f36bbaed12'
def sha(v):return hashlib.sha256(v.detach().numpy().tobytes()).hexdigest()
def metadata(v):return dict(shape=list(v.shape),dtype=str(v.dtype),stride=list(v.stride()),contiguous=v.is_contiguous())
def cpu_info():
 p=pathlib.Path('/proc/cpuinfo');out={}
 if p.exists():
  for line in p.read_text().split('\n'):
   if not line:break
   key,_,v=line.partition(':')
   if key.strip() in ('model name','flags','cpu family','model','stepping','vendor_id'):out[key.strip()]=v.strip()
 return dict(machine=platform.machine(),torch=torch.__version__,torch_build=torch.__config__.show(),capability=torch.backends.cpu.get_cpu_capability(),threads=torch.get_num_threads(),interop_threads=torch.get_num_interop_threads(),deterministic=torch.are_deterministic_algorithms_enabled(),cpu=out)
def main():
 a=argparse.ArgumentParser()
 for k in ('old-manifest','control-report','data','out'):a.add_argument('--'+k,required=True)
 a.add_argument('--acquire',action='store_true',help='Explicit one-time old20 public acquisition only; root approval needed');z=a.parse_args();root=pathlib.Path(z.data)
 assert c.sha(pathlib.Path(z.old_manifest))==OLD_MANIFEST and c.sha(pathlib.Path(z.control_report))==CONTROL_REPORT
 manifest=json.load(open(z.old_manifest));rio.validate_public(manifest);rows=[r for r in manifest['rows'] if r['split']=='train'];assert len(rows)==20
 report=json.load(open(z.control_report));expected=d.verify_control(report,INITIAL,CONTROL,INPUT_DIGEST,DECODER)
 if z.acquire:
  root.mkdir(exist_ok=False);rio.fetch_all(rows,root)
 for r in rows:assert c.sha(c.valid_path(root,r['id']+'.png'))==r['normalized_sha256']
 torch.set_num_threads(4);torch.use_deterministic_algorithms(True);a,b=c.matched_models(421);initial=c.tensor_hash(a);del a,b
 labels=torch.stack([c.tokenize(cl) for cl in ('chair','lamp')])
 def build():
  pool=[];order=[]
  for cl in ('chair','lamp'):
   rr=sorted([r for r in rows if r['category']==cl],key=lambda r:r['id']);order.append(rr)
   imgs=[torch.from_numpy(np.array(Image.open(root/(r['id']+'.png')),dtype=np.float32)).permute(2,0,1)/255 for r in rr]
   pool.append(F.interpolate(torch.stack(imgs),size=64,mode='bilinear',align_corners=False,antialias=True)*2-1)
  assert [len(x) for x in pool]==[12,8]
  return pool,order
 def assess(pool,order):
  components={};first=None;matches=0
  for n in range(600):
   q=c.plan_step(n,8181,12,8);v=d.prepare(pool,labels,q);selected=torch.stack([pool[i][int(q['indices'][i])] for i in range(2)])
   chosen=[order[i][int(q['indices'][i])] for i in range(2)]
   fields={'source_ids':hashlib.sha256('|'.join(x['id'] for x in chosen).encode()).hexdigest(),'selected_x64':sha(selected),'flips':sha(q['flips']),'t':sha(q['timesteps']),'noise':sha(q['noise']),'drop':sha(q['drop']),'target':sha(v['target']),'condition_ids':sha(v['ids']),'noisy':sha(v['noisy']),'schedule':sha(c.schedule()),'input':v['sha']}
   for k,h in fields.items():components.setdefault(k,[]).append(h)
   if v['sha']==expected[n]:matches+=1
   elif first is None:first=dict(index=n,expected=expected[n],actual=v['sha'],components=fields,chosen=[dict(id=x['id'],raw_sha256=x['source_sha256'],normalized_sha256=x['normalized_sha256']) for x in chosen],tensor_metadata={k:metadata(q[k]) for k in ('noise','timesteps','flips','drop')},prepared_metadata={k:metadata(v[k]) for k in ('target','noisy','t','ids')},selected_metadata=metadata(selected))
  return dict(matches=matches,first_mismatch=first,aggregate={k:hashlib.sha256(('\n'.join(v)+'\n').encode()).hexdigest() for k,v in components.items()})
 old,order=build()
 before=assess(old,order);repeat=assess(old,order)
 # Synthetic same-size expanded pool allocation only, no source fetch or training.
 dummy=[F.interpolate(torch.zeros((24,3,128,128),dtype=torch.float32),size=64,mode='bilinear',align_corners=False,antialias=True)*2-1 for _ in range(2)]
 after=assess(old,order);rebuilt,order2=build();rebuild=assess(rebuilt,order2)
 result=dict(initial_hash=initial,expected_initial=INITIAL,environment=cpu_info(),before=before,repeat=repeat,after_synthetic_pool=after,rebuilt_after_pool=rebuild,rebuild_x64_max_abs=[float((x-y).abs().max()) for x,y in zip(old,rebuilt)],pool_shapes=[metadata(x) for x in old],synthetic_shapes=[metadata(x) for x in dummy],note='No optimizer or model inference, no audit/source image artifacts. Existing public old train20 only.')
 out=pathlib.Path(z.out);out.mkdir(exist_ok=False);(out/'input-diagnostic.json').write_text(json.dumps(result,indent=2))
 print('ORIGIN_INPUT_DIAGNOSTIC',json.dumps(result),flush=True)
if __name__=='__main__':main()
