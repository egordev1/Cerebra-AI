"""Generate one unselected scene from two learned checkpoints and independent seeds."""
import argparse,pathlib
import numpy as np
import torch
from PIL import Image
from factored import Plan,Continuous,sample_plan,sample_flow
from plan_codec import LEGAL,decode
import scenes

def infer(label,plan_seed,continuous_seed,audit_batch_replay=False):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    p=Plan(LEGAL)
    f=Continuous()
    folder=pathlib.Path(__file__).resolve().parent
    for model,name in ((p,'plan-ema.pt'),(f,'continuous-ema.pt')):
        ck=torch.load(folder/name,map_location='cpu',weights_only=True)
        assert all(torch.isfinite(v).all() for v in ck['weights'].values())
        model.load_state_dict(ck['weights'],strict=True)
        model.eval()
    # Original evaluation used a 32-scene batch; preserve operation shape.
    if audit_batch_replay and label!=0:
        raise ValueError("Audit replay returns the first cabin of a balanced batch")
    labels=[i//8 for i in range(32)] if audit_batch_replay else [label]*32
    q=sample_plan(p,[plan_seed+i for i in range(32)],labels)
    c=sample_flow(f,[continuous_seed+i for i in range(32)],labels,q,80).numpy()
    v=decode(q[0].numpy(),c[0],label)
    return q[0].numpy(),c[0],v

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--class',dest='label',choices=scenes.CLASSES,required=True)
    a.add_argument('--plan-seed',type=int,required=True)
    a.add_argument('--continuous-seed',type=int,required=True)
    a.add_argument('--audit-batch-replay',action='store_true')
    a.add_argument('--out',type=pathlib.Path,required=True)
    x=a.parse_args()
    q,c,v=infer(scenes.CLASSES.index(x.label),x.plan_seed,x.continuous_seed,x.audit_batch_replay)
    x.out.mkdir(parents=True,exist_ok=True)
    np.savez(x.out/'scene.npz',plan=q,continuous=c,scene=v)
    for view in ('front','oblique'):
        Image.fromarray(scenes.render(v,view)).save(x.out/(view+'.png'))
    print('Physical validation:',scenes.validate(v,scenes.CLASSES.index(x.label)))
