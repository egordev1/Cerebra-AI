"""Own Origin synthetic RGB64 diagnostic: noise + class, optional learned color-noise correction.
No external models, input photos, data manifests, training, or network.
"""
import argparse,hashlib,json
from pathlib import Path
import torch
from PIL import Image
from flow import Flow,sample
from denoise import Denoise
ROOT=Path(__file__).resolve().parent
CLASSES=('chair','table','lamp','building')
FLOW_SHA='b7034327647e16a28e6977f70b5e3194fb0e097b7fe5072ea5c2902851d0c36b'
DENOISE_SHA='9b5805d8cae455071976fd411d5b80846a74bab50b61a91485d6c4349a7ead05'
def load_model(cls,name,want,steps):
 p=ROOT/name;assert hashlib.sha256(p.read_bytes()).hexdigest()==want,'checkpoint SHA256 mismatch'
 d=torch.load(p,map_location='cpu',weights_only=True)
 allowed={'weights','steps','train_npz_sha256','resolution','scope'}|({'classes'} if cls is Flow else set())
 assert set(d)==allowed and d['steps']==steps and d['resolution']==64
 assert all(isinstance(t,torch.Tensor) and torch.isfinite(t).all().item() for t in d['weights'].values())
 if cls is Flow:assert tuple(d['classes'])==CLASSES
 model=cls().eval();model.load_state_dict(d['weights'],strict=True);return model

def pixel_hash(a):return hashlib.sha256(a.tobytes()).hexdigest()
@torch.inference_mode()
def infer(seed,label,corrected=False):
 if label not in CLASSES or type(seed) is not int or not 0<=seed<2**63-8:raise ValueError('class or seed invalid')
 torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.manual_seed(6715)
 flow=load_model(Flow,'flow-ema.pt',FLOW_SHA,3200)
 # Match frozen diagnostic's batch-of-eight numerical path. Companion samples are not returned.
 # Only fresh noise and the requested class are provided; no target image enters sampling.
 x=sample(flow,list(range(seed,seed+8)),[CLASSES.index(label)]*8,40)
 q=((x+1)*127.5).clamp(0,255).round().byte();raw=q[0].permute(1,2,0).numpy()
 if not corrected:return raw,None
 den=load_model(Denoise,'denoise-ema.pt',DENOISE_SHA,2500)
 z=den(q.float()/255).clamp(0,1);out=(z*255).clamp(0,255).round().byte()[0].permute(1,2,0).numpy()
 return raw,out

def main():
 p=argparse.ArgumentParser(description='Synthetic Origin RGB64 diagnostic, not photographs or release');p.add_argument('--class',dest='label',required=True,choices=CLASSES);p.add_argument('--seed',type=int,required=True);p.add_argument('--raw',required=True,type=Path);p.add_argument('--corrected',type=Path);a=p.parse_args()
 if a.corrected and a.raw.resolve()==a.corrected.resolve():p.error('raw and corrected paths must differ')
 raw,z=infer(a.seed,a.label,a.corrected is not None);Image.fromarray(raw).save(a.raw)
 if z is not None:Image.fromarray(z).save(a.corrected)
 print(json.dumps({'scope':'synthetic RGB64 diagnostic only, no photo or release','seed':a.seed,'class':a.label,'raw_pixel_sha256':pixel_hash(raw),'corrected_pixel_sha256':pixel_hash(z) if z is not None else None}))
if __name__=='__main__':main()
