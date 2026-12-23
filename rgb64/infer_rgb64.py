import argparse,pathlib,sys,torch
from PIL import Image
from torch.nn import functional as F
D=pathlib.Path(__file__).parent;R=D.parent;sys.path.insert(0,str(R))
from uria_residual_model import UriaResidualAE
from uria_rgb64_model import RGB64Uria,tokenize,schedule
p=argparse.ArgumentParser();p.add_argument('--model',choices=['detail','transfer'],default='detail');p.add_argument('--class',dest='cls',choices=['apple','cup'],required=True);p.add_argument('--seed',type=int,default=29601);p.add_argument('--out',required=True);a=p.parse_args();torch.set_num_threads(4)
m=RGB64Uria();ck=torch.load(D/f'uria-rgb64-{a.model}-candidate.pt',map_location='cpu',weights_only=True);m.load_state_dict(ck['denoiser']);m.eval();dec=UriaResidualAE();dec.load_state_dict(torch.load(R/'uria-residual-native128-candidate.pt',map_location='cpu',weights_only=True)['weights']);dec.eval();label=tokenize({'apple':'фотография яблока','cup':'фотография чашки'}[a.cls])[None];bar=schedule();g=torch.Generator().manual_seed(a.seed);x=torch.randn((1,3,64,64),generator=g);ts=torch.linspace(999,0,32).round().long().tolist()
with torch.inference_mode():
 for i,t in enumerate(ts):
  alpha=bar[t];prev=bar[ts[i+1]] if i+1<len(ts) else x.new_tensor(1);ti=torch.full((1,),t);u,c=m(torch.cat([x,x]),torch.cat([ti,ti]),torch.cat([torch.zeros_like(label),label])).chunk(2);x0=(u+2*(c-u)).clamp(-1,1);eps=(x-alpha.sqrt()*x0)/(1-alpha).sqrt().clamp(min=1e-8);x=prev.sqrt()*x0+(1-prev).sqrt()*eps
 out=dec.decode(F.pixel_unshuffle(((x.clamp(-1,1)+1)/2).clamp(0,1),2));Image.fromarray((out[0].permute(1,2,0).clamp(0,1)*255).round().to(torch.uint8).numpy()).save(a.out)
