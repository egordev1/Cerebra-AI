import torch,sys,time,resource
from uria import Config,Uria
torch.set_num_threads(1);torch.set_num_interop_threads(1)
ck=torch.load(sys.argv[1],map_location='cpu',weights_only=True,mmap=True)
cfg=Config(**ck['config'])
with torch.device('meta'): model=Uria(cfg)
model.load_state_dict({k:v.float() for k,v in ck['weights'].items()},assign=True);del ck
model.eval()
with torch.inference_mode():
 torch.onnx.export(model,(torch.randn(1,3,32,32),torch.tensor([999]),torch.tensor([[1,5,8]])),sys.argv[2],input_names=['x','t','tokens'],output_names=['pred'],opset_version=18,dynamo=False,do_constant_folding=True,export_params=True)
print('Exported',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,flush=True)
