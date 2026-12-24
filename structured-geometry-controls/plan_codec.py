"""Factored categorical plan & continuous scene coordinates. Exact vector decoder, no repair."""
import numpy as np
import scenes as s,relative as r
V=15
TOKEN_NAMES=('inactive','box','gable','annex-left-box','annex-left-gable','annex-right-box','annex-right-gable','front-box','front-gable','right-box','right-gable','back-box','back-gable','left-box','left-gable')
LEGAL=np.zeros((18,V),dtype=bool)
LEGAL[:,0]=True
for i in [0,1,3,4,14,15,16,17]:LEGAL[i,1:3]=True
LEGAL[2,3:7]=True;LEGAL[5:14,7:15]=True


def decode(plan,continuous,label):
 """Use sampled token face/side explicitly, even out-of-range continuous gaps."""
 q=np.asarray(plan);c=np.asarray(continuous,np.float64)
 if q.shape!=(18,) or c.shape!=(18,10) or not np.issubdtype(q.dtype,np.integer) or np.any(q<0) or np.any(q>=V):raise ValueError('bad plan shape/token')
 if not LEGAL[np.arange(18),q].all():raise ValueError('syntactically illegal token')
 if not np.isfinite(c).all():raise ValueError('nonfinite continuous')
 active=q!=0;a=np.zeros((18,12),np.float64);a[:,0]=np.where(active,1.,-1.);a[active,1:11]=c[active];a[:,11]=np.where(active,np.where(q%2==0,1.,-1.),0.)
 # Decode every parent transform independently of active status. An inactive parent does not deactivate a sampled child.
 p=s.decode(a).copy()
 for i in [0,1,2,14,15,16,17,3,4,*range(5,14)]:
  z=a[i,1:8];u=p[i];u[6]=z[6]*r.YAW
  if i==0:u[2]=z[2]*r.GAP+u[5]/2;continue
  if i in (1,14,15,16,17):
   par=p[0];u[:2]=r.uncenter2(z[:2],par);u[3:5]=r.unratio(z[3:5],par[3:5]);u[2]=r.top(par)+z[2]*r.GAP+u[5]/2;continue
  if i==2:
   m=p[1];side=1 if q[i] in (5,6) else -1;u[3:5]=r.unratio(z[3:5],m[3:5]);u[0]=r.edge(m,0,side)+side*u[3]/2+z[0]*r.GAP;u[1]=m[1]+z[1]*m[4]/2;u[2]=r.top(p[0])+z[2]*r.GAP+u[5]/2;continue
  if i in (3,4):
   par=p[0] if i==3 and label==3 else p[1 if i==3 else 2];zparent=p[14] if i==3 and label==3 else par;u[:2]=r.uncenter2(z[:2],par);u[3:5]=r.unratio(z[3:5],par[3:5],.70,1.50);u[2]=r.top(zparent)+z[2]*r.GAP+u[5]/2;continue
  # Token fixes categorical choice; continuous signed gap can be arbitrarily large and invalidate geometry.
  m=p[1];fi=(int(q[i])-7)//2 if active[i] else 0;ax,side,_=r.FACES[fi];t=1-ax
  u[t]=m[t]+z[0]*m[t+3]/2;u[ax]=r.edge(m,ax,side)+side*z[1]*r.GAP;u[t+3]=r.unratio(z[3],m[t+3],.03,.50);u[ax+3]=r.dec(z[4],.02,.15);u[5]=r.unratio(z[5],m[5],.03,.60);u[2]=r.bottom(m)+z[2]*r.GAP+u[5]/2 if i==5 else r.bottom(m)+r.dec(z[2],0.,1.)*m[5]
 b=np.column_stack([a[:,0],r.enc(p,s.LOW,s.HIGH)]);b[~active,1:]=0.;return b.astype(np.float32)

