"""Self-authored building scene vectors; pure 128px triangle renderer from vector only."""
import numpy as np, math
CLASSES=('cabin','townhouse','tower','pavilion'); S=128
SLOTS=('foundation','main','annex','main_roof','annex_roof','door',*[f'window_{i}' for i in range(8)],*[f'column_{i}' for i in range(4)])
FEATURES=('presence','x','y','z','width','depth','height','yaw','red','green','blue','type')
LOW=np.array([-2.,-2.,0.,.02,.02,.02,-math.pi,0.,0.,0.,-1.]);HIGH=np.array([2.,2.,4.,3.5,3.5,3.5,math.pi,255.,255.,255.,1.])
def decode(v):
 a=np.asarray(v,float);assert a.shape[-1]==12;return (a[...,1:]+1)*.5*(HIGH-LOW)+LOW


def validate(v,label):
 a=np.asarray(v);bad=[]
 if a.shape!=(18,12) or not np.isfinite(a).all():return False,['shape/nonfinite']
 active=a[:,0]>0;p=decode(a);c=p[:,:3];d=p[:,3:6];lo=c-d/2;hi=c+d/2
 if np.any(np.abs(a[active])>1.03):bad.append('parameter_bounds')
 if np.any(d[active]<=0):bad.append('nonpositive_dims')
 if not active[0]:return False,bad+['foundation_missing']
 if abs(lo[0,2])>.08:bad.append('foundation_above_ground')
 floor=hi[0,2]
 def supported(i,j):return abs(lo[i,2]-hi[j,2])<.12 and abs(c[i,0]-c[j,0])<max(d[j,0]*.20,.12) and abs(c[i,1]-c[j,1])<max(d[j,1]*.20,.12) and d[i,0]>=d[j,0]*.72 and d[i,1]>=d[j,1]*.72
 def onbase(i):return abs(lo[i,2]-floor)<.10 and np.all(lo[i,:2]>=lo[0,:2]-.10) and np.all(hi[i,:2]<=hi[0,:2]+.10)
 if label==3:
  if active[1] or active[2] or np.any(active[5:14]):bad.append('pavilion_has_walls_openings')
  if not active[3] or sum(active[14:18])<4:bad.append('pavilion_support_missing')
  if active[3]:
   for i in range(14,18):
    if active[i] and (not onbase(i) or abs(hi[i,2]-lo[3,2])>.12 or np.any(c[i,:2]<lo[3,:2]-.08) or np.any(c[i,:2]>hi[3,:2]+.08)):bad.append('column_support')
 else:
  if not active[1] or not active[3]:bad.append('mass_roof_missing')
  elif not onbase(1) or not supported(3,1):bad.append('main_support')
  if active[2]:
   if not active[4] or not onbase(2) or not supported(4,2) or not active[1] or min(abs(lo[2,0]-hi[1,0]),abs(hi[2,0]-lo[1,0]))>.13 or abs(c[2,1]-c[1,1])>(d[1,1]+d[2,1])*.5:bad.append('annex_support_attachment')
  elif active[4]:bad.append('orphan_annex_roof')
  if active[1]:
   def attached(i):
    # Box opening is thin on either front/back or left/right surface, with other axis and height inside mass.
    for ax in (0,1):
     other=1-ax
     boundary=min(abs(c[i,ax]-lo[1,ax]),abs(c[i,ax]-hi[1,ax]))<.12
     if boundary and d[i,ax]<.14 and lo[i,other]>=lo[1,other]-.06 and hi[i,other]<=hi[1,other]+.06 and lo[i,2]>=lo[1,2]-.07 and hi[i,2]<=hi[1,2]+.07:return True
    return False
   if not active[5] or not attached(5) or abs(lo[5,2]-floor)>.09:bad.append('door_attachment')
   if sum(active[6:14])<2 or any(active[i] and not attached(i) for i in range(6,14)):bad.append('window_attachment')
  if np.any(active[14:18]):bad.append('unexpected_columns')
 # Basic roof geometry shouldn't overlap other major unsupported pieces. Source all axes aligned.
 if any(active[i] and abs(p[i,6])>.20 for i in range(18)):bad.append('offaxis_orientation')
 return not bad,bad


def mesh_box(size):
 q=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]],float)*size/2
 faces=[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)];return np.stack([q[[f[0],f[1],f[2]]] if i==0 else q[[f[0],f[2],f[3]]] for f in faces for i in range(2)])
def mesh_roof(size):
 w,d,h=size;q=np.array([[-w/2,-d/2,-h/2],[w/2,-d/2,-h/2],[w/2,d/2,-h/2],[-w/2,d/2,-h/2],[-w/2,0,h/2],[w/2,0,h/2]])
 return q[[[0,1,5],[0,5,4],[3,4,5],[3,5,2],[0,4,3],[1,2,5],[0,3,2],[0,2,1]]]
def project(points,cam,target,focal):
 f=target-cam;f/=np.linalg.norm(f);r=np.cross(f,[0.,0.,1.]);r/=np.linalg.norm(r);u=np.cross(r,f);rel=points-cam;z=rel@f;return np.column_stack((S/2+focal*(rel@r)/z,S/2-focal*(rel@u)/z,z))
def raster(img,depth,v,col):
 x,y,z=v.T
 if np.any(z<=.01) or not np.isfinite(v).all():return
 lo=np.maximum(np.floor([x.min(),y.min()]).astype(int),0);hi=np.minimum(np.ceil([x.max(),y.max()]).astype(int),S-1)
 if np.any(hi<lo):return
 xg,yg=np.meshgrid(np.arange(lo[0],hi[0]+1)+.5,np.arange(lo[1],hi[1]+1)+.5);den=(y[1]-y[2])*(x[0]-x[2])+(x[2]-x[1])*(y[0]-y[2])
 if abs(den)<1e-8:return
 a=((y[1]-y[2])*(xg-x[2])+(x[2]-x[1])*(yg-y[2]))/den;b=((y[2]-y[0])*(xg-x[2])+(x[0]-x[2])*(yg-y[2]))/den;c=1-a-b;dz=1/np.maximum(a/z[0]+b/z[1]+c/z[2],1e-8);q=depth[lo[1]:hi[1]+1,lo[0]:hi[0]+1];ok=(a>=-1e-6)&(b>=-1e-6)&(c>=-1e-6)&(dz<q);q[ok]=dz[ok];img[lo[1]:hi[1]+1,lo[0]:hi[0]+1][ok]=np.clip(col,0,255).astype(np.uint8)
def render(v,view='front'):
 """No label or procedural placement: every active slot decoded/sampled exactly once."""
 a=np.asarray(v);p=decode(a);mesh=[];colors=[]
 for r,active in zip(p,a[:,0]>0):
  if not active:continue
  c=r[:3];size=r[3:6];yaw=r[6];col=r[7:10];typ=r[10]
  t=(mesh_roof if typ>0 else mesh_box)(size);rot=np.array([[math.cos(yaw),-math.sin(yaw),0],[math.sin(yaw),math.cos(yaw),0],[0,0,1.]])
  t=t@rot.T+c;mesh.extend(t);colors.extend([col]*len(t))
 bg=np.array([238,239,235],float);img=np.clip(np.broadcast_to(bg,(S,S,3))+np.linspace(6,-15,S)[:,None,None],0,255).astype(np.uint8).copy()
 if not mesh:return img
 tris=np.stack(mesh);points=tris.reshape(-1,3);depth=np.full((S,S),np.inf);yaw=.08 if view=='front' else .65
 # Fixed photo-booth camera framing, not fit per scene. No geometry changes.
 cam=np.array([math.sin(yaw)*6.8,-math.cos(yaw)*6.8,3.5]);target=np.array([0.,0.,1.58]);focal=180.;light=np.array([-.45,-.58,1.]);light/=np.linalg.norm(light)
 sh=tris.copy();sh[:,:,:2]-=sh[:,:,2,None]*light[None,None,:2]/light[2];sh[:,:,2]=0
 for q in project(sh.reshape(-1,3),cam,target,focal).reshape(-1,3,3):raster(img,depth,q,bg*.83)
 norm=np.cross(tris[:,1]-tris[:,0],tris[:,2]-tris[:,0]);norm/=np.maximum(np.linalg.norm(norm,axis=1)[:,None],1e-8);shade=.43+.53*np.maximum(0,norm@light)+.07*np.maximum(0,norm[:,2]);
 for q,col,fac in zip(project(points,cam,target,focal).reshape(-1,3,3),colors,shade):raster(img,depth,q,col*fac)
 return img


