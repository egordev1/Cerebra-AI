"""No Torch dependency: V3 sample using actual x0 denoiser and optional CFG."""
import numpy as np,time
def sample(session,noise,tokens,abar,ts,scale,deadline=None):
 if scale not in (1,2):raise ValueError("Unverified CFG")
 x=noise.copy()
 for i,t in enumerate(ts):
  if deadline is not None and time.monotonic()>deadline:raise TimeoutError("Generation deadline")
  ti=np.array([t],dtype=np.int64)
  a=abar[t];prev=abar[ts[i+1]] if i+1<len(ts) else np.float32(1)
  cond=session.run(["pred"],{"x":x,"t":ti,"tokens":tokens})[0]
  if scale==1:pred=cond
  else:
   uncond=session.run(["pred"],{"x":x,"t":ti,"tokens":np.zeros_like(tokens)})[0]
   pred=uncond+np.float32(scale)*(cond-uncond)
  # V3 predicts clean x0 directly; never use V1 noise-prediction inversion.
  x0=np.clip(pred,-1,1).astype(np.float32,copy=False)
  eps=(x-np.sqrt(a)*x0)/max(np.sqrt(1-a,dtype=np.float32),1e-8)
  x=np.sqrt(prev)*x0+np.sqrt(1-prev,dtype=np.float32)*eps
 if not np.isfinite(x).all():raise ValueError("Nonfinite image")
 return np.clip(x,-1,1)
