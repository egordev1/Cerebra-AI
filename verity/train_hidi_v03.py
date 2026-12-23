import json, hashlib, re, math
from pathlib import Path
import numpy as np
labels=['failure','pass']
data=json.loads(Path('lumina_v03_rows.json').read_text())
D=768
def bucket(s):return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8],'big')
def words(s):return re.findall(r'\w+',s.lower(),re.UNICODE)
def features(r):
 # Inputs ONLY task kind, prompt, context, generated answer.
 # Reference/required/excluded/label fields are not used in feature extraction.
 x=np.zeros(D,np.float32)
 for role,text in [('q',r['prompt']),('c',r.get('context','')),('a',r['output'])]:
  text=re.sub(r'\s+',' ',text.lower())
  for n in (2,3,4):
   for i in range(len(text)-n+1):
    h=bucket(role+text[i:i+n])
    x[h%(D-20)]+=1 if ((h>>20)&1) else -1
 x[:D-20]/=max(1,np.linalg.norm(x[:D-20]))
 p=r['prompt'];c=r.get('context','');o=r['output'];a=words(o);b=words(p);d=words(c);sa=set(a);sb=set(b);sd=set(d)
 quoted=re.findall(r'«([^»]+)»',p);q=words(' '.join(quoted))
 vals=[len(p)/256,len(c)/256,len(o)/64,len(a)/8,len(sa)/max(1,len(a)),len(sa&sb)/max(1,len(sa)),len(sa&sd)/max(1,len(sa)),len(sa&set(q))/max(1,len(sa)),float(bool(a) and all(t in b+d for t in a)),float(bool(a) and all(t in q for t in a)),float(bool(a) and bool(q) and a[0]==q[0]),float(bool(a) and bool(q) and a[0]==q[-1]),float(bool(a) and len(q)>1 and a[0]==q[1]),float(bool(a) and len(q)>2 and a[0]==q[2]),float(o.strip().isdigit()),o.count(',')/4,float(r['kind']=='operation'),float(r['kind']=='binding'),float(o.strip() in p),float(o.strip() in c and bool(c))]
 x[-20:]=np.clip(vals,-2,2)
 return x
def matrix(a):return np.stack([features(r) for r in a]),np.array([r['label'] for r in a],np.int64)
X,Y=matrix(data['train']);V,U=matrix(data['dev']);T,W=matrix(data['test'])
rng=np.random.default_rng(42);hidden=32
A=(rng.normal(size=(D,hidden))*0.06).astype('float32');B=np.zeros(hidden,'float32');C=(rng.normal(size=(hidden,2))*0.12).astype('float32');E=np.zeros(2,'float32')
params=[A,B,C,E];m=[np.zeros_like(p) for p in params];v=[np.zeros_like(p) for p in params];step=0
weights=(len(Y)/(2*np.bincount(Y,minlength=2)))*np.array([2.0,1.0],dtype=np.float32)
weights/=np.mean(weights[Y]) # fixed extra cost for falsely passing a wrong answer
def run(x):
 z=x@A+B;h=np.maximum(z,0);logits=h@C+E;logits-=logits.max(axis=1,keepdims=True);p=np.exp(logits);p/=p.sum(1,keepdims=True);return z,h,p
def loss(x,y):return float(-np.log(np.clip(run(x)[2][np.arange(len(y)),y],1e-8,1)).mean())
curve=[];best=(1e9,None,0)
for epoch in range(1,61):
 for ii in np.array_split(rng.permutation(len(Y)),math.ceil(len(Y)/32)):
  x=X[ii];y=Y[ii];z,h,p=run(x);d=p.copy();d[np.arange(len(y)),y]-=1;d*=weights[y,None];d/=len(y);dh=(d@C.T)*(z>0)
  grads=[x.T@dh,dh.sum(0),h.T@d,d.sum(0)];step+=1
  for k,(w,g) in enumerate(zip(params,grads)):
   g=g+1e-4*w;m[k]=.9*m[k]+.1*g;v[k]=.999*v[k]+.001*g*g
   w-=.002*(m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1e-8)
 tl,dl=loss(X,Y),loss(V,U);curve.append({'epoch':epoch,'train_loss':tl,'dev_loss':dl})
 if dl<best[0]:best=(dl,[p.copy() for p in params],epoch)
for p,z in zip(params,best[1]):p[:]=z

# All threshold decisions selected on V19 calibration only, never V20 test.
def inference(weights,x):
 z=x@weights[0]+weights[1];h=np.maximum(z,0);logits=h@weights[2]+weights[3];logits-=logits.max(axis=1,keepdims=True);p=np.exp(logits);return p/p.sum(1,keepdims=True)
grid=(.5,.6,.7,.8,.85,.9,.95,.975,.99)
def select(dev,y):
 cls=dev.argmax(1);score=dev.max(1);res={}
 for c in (0,1):
  viable=[]
  for t in grid:
   keep=(cls==c)&(score>=t);n=int(keep.sum());bad=int((keep&(y!=c)).sum())
   # For pass, no observed false passes and >=3 accepted. For failure, >=5 accepted & >=95% correct.
   if (c==1 and n>=3 and bad==0) or (c==0 and n>=5 and (n-bad)/n>=.95):
    viable.append((n,t,bad))
  res[str(c)]=max(viable,key=lambda x:(x[0],x[1]))[1] if viable else 1.01
 return res
def metrics(q,y,thresholds):
 p=q.argmax(1);score=q.max(1);cm=np.zeros((2,2),int)
 for a,b in zip(y,p):cm[a,b]+=1
 precision=[];recall=[];f1=[]
 for i in range(2):
  pp=cm[i,i]/max(1,cm[:,i].sum());rr=cm[i,i]/max(1,cm[i,:].sum());precision.append(pp);recall.append(rr);f1.append(2*pp*rr/max(1e-12,pp+rr))
 mask=np.array([v>=thresholds[str(int(c))] for c,v in zip(p,score)],bool);accept0=mask&(p==0);accept1=mask&(p==1)
 return dict(raw_accuracy=float((y==p).mean()),raw_macro_f1=float(np.mean(f1)),raw_confusion=cm.tolist(),raw_false_pass=int(((y==0)&(p==1)).sum()),accepted=int(mask.sum()),coverage=float(mask.mean()),accepted_accuracy=float((p[mask]==y[mask]).mean()) if mask.any() else None, accepted_failure=int(accept0.sum()), true_failure=int((accept0&(y==0)).sum()), false_failure=int((accept0&(y==1)).sum()), accepted_pass_like=int(accept1.sum()), false_pass_like=int((accept1&(y==0)).sum()), true_pass_like=int((accept1&(y==1)).sum()),abstained=int((~mask).sum()),failure_total=int((y==0).sum()),true_pass_total=int((y==1).sum()))
oldfile=np.load('lumina_critic_weights.npz',allow_pickle=False);old=[oldfile[n] for n in ('A','B','C','E')]
v02_dev=inference(old,V);v02_test=inference(old,T);v03_dev=run(V)[2];v03_test=run(T)[2]
t02=select(v02_dev,U);t03=select(v03_dev,U)
majority=np.zeros_like(v03_test);majority[:,np.bincount(Y,minlength=2).argmax()]=1
report={
 'task':'Lumina exact operation and binding only; retrospective later-version replay on families withheld from training',
 'parameters':int(sum(x.size for x in params)), 'sizes':{k:len(data[k]) for k in ('train','dev','test')}, 'group_counts':{k:len(set(r['family'] for r in data[k])) for k in ('train','dev','test')},
 'classes':{k:np.bincount(y,minlength=2).tolist() for k,y in [('train',Y),('dev',U),('test',W)]}, 'epochs':60,'selected_epoch':best[2],'curve':curve,
 'selection_rule':'V19 dev only: pass-like minimum 3 accepted and zero observed false passes; failure minimum 5 and >=95% observed precision; maximize observed coverage else threshold>1',
 'v02_thresholds':t02,'v03_thresholds':t03,
 'v02_dev':metrics(v02_dev,U,t02),'v03_dev':metrics(v03_dev,U,t03),
 'v02_test':metrics(v02_test,W,t02),'v02_legacy_test_0_7':metrics(v02_test,W,{'0':.7,'1':.7}),
 'v03_test':metrics(v03_test,W,t03),'v03_raw_test':metrics(v03_test,W,{'0':0,'1':0}),'majority_test':metrics(majority,W,{'0':0,'1':0}),
 'examples':[
  {'kind':r['kind'],'family':r['family'],'prompt':r['prompt'],'context':r.get('context',''),'output':r['output'],'reference':r['reference'],'label':r['label'],'v02':list(map(float,p2)),'v03':list(map(float,p3))}
 for r,p2,p3 in zip(data['test'],v02_test,v03_test)],
 'limits':'No new task generality proven: these families were withheld from training but previous V18 test used same families. V20 raw outputs are later version, no normalized prompt overlap with training/calibration. Small correlated suite. No score calibration guarantee, no automatic certification or code execution. A prediction resembling pass is always awaiting actual reference/native checks.'
}
Path('Hidi-v03-metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
np.savez_compressed('Hidi-v03-lumina-weights.npz',A=A,B=B,C=C,E=E)
print(json.dumps({k:v for k,v in report.items() if k not in ('curve','examples')},indent=2))
