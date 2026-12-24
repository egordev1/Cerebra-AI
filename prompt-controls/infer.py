"""Generate one unselected scene from a supported prompt and two independent seeds."""
import argparse,pathlib
import numpy as np
import torch
from PIL import Image
from prompted import Plan,Continuous,sample_plan,sample_flow
from plan_codec import LEGAL,decode
from prompt_codec import parse_prompt
import scenes

def infer_batch(prompts,plan_seeds,continuous_seeds):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    rows=[parse_prompt(p) for p in prompts]
    labels=[r[0] for r in rows]
    attrs=torch.tensor([r[1:] for r in rows],dtype=torch.long)
    p=Plan(LEGAL)
    f=Continuous()
    folder=pathlib.Path(__file__).resolve().parent
    for model,name in ((p,'plan-ema.pt'),(f,'continuous-ema.pt')):
        ck=torch.load(folder/name,map_location='cpu',weights_only=True)
        assert all(torch.isfinite(v).all() for v in ck['weights'].values())
        model.load_state_dict(ck['weights'],strict=True)
        model.eval()
    q=sample_plan(p,plan_seeds,labels,attrs)
    c=sample_flow(f,continuous_seeds,labels,q,attrs,80).numpy()
    v=np.stack([decode(a,b,l) for a,b,l in zip(q.numpy(),c,labels)])
    return q.numpy(),c,v

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--prompt',required=True)
    a.add_argument('--plan-seed',type=int,required=True)
    a.add_argument('--continuous-seed',type=int,required=True)
    a.add_argument('--out',type=pathlib.Path,required=True)
    x=a.parse_args()
    q,c,v=infer_batch([x.prompt],[x.plan_seed],[x.continuous_seed])
    x.out.mkdir(parents=True,exist_ok=True)
    np.savez(x.out/'scene.npz',plan=q[0],continuous=c[0],scene=v[0])
    for view in ('front','oblique'):
        Image.fromarray(scenes.render(v[0],view)).save(x.out/(view+'.png'))
    print('Physical validation:',scenes.validate(v[0],parse_prompt(x.prompt)[0]))
