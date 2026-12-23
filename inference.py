import sys,pathlib,torch,numpy as np
from PIL import Image,ImageOps
from uria_residual_model import UriaResidualAE
if len(sys.argv)!=3: raise SystemExit('Usage: python inference.py input.png output.png')
root=pathlib.Path(__file__).parent
checkpoint=torch.load(root/'uria-residual-native128-candidate.pt',map_location='cpu',weights_only=True)
model=UriaResidualAE();model.load_state_dict(checkpoint['weights'],strict=True);model.eval()
im=ImageOps.fit(Image.open(sys.argv[1]).convert('RGB'),(128,128),method=Image.Resampling.LANCZOS)
x=torch.from_numpy(np.array(im,dtype=np.float32)).permute(2,0,1).unsqueeze(0)/255
with torch.inference_mode(): y,z=model(x)
Image.fromarray((y[0].permute(1,2,0).clamp(0,1)*255).round().to(torch.uint8).numpy()).save(sys.argv[2])
