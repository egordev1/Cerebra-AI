import json, hashlib, re, math
from pathlib import Path
import numpy as np
labels=['failure','pass']
data=json.loads(Path('lumina_rows.json').read_text())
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
weights=len(Y)/(2*np.bincount(Y,minlength=2))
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
probs=run(T)[2];pred=probs.argmax(1);maj=np.bincount(Y,minlength=2).argmax()
def scores(y,p):
 cm=np.zeros((2,2),int)
 for a,b in zip(y,p):cm[a,b]+=1
 precision=[];recall=[];f1=[]
 for i in range(2):
  pp=cm[i,i]/max(1,cm[:,i].sum());rr=cm[i,i]/max(1,cm[i,:].sum());precision.append(pp);recall.append(rr);f1.append(2*pp*rr/max(1e-12,pp+rr))
 return dict(accuracy=float((y==p).mean()),precision=precision,recall=recall,macro_f1=float(np.mean(f1)),confusion=cm.tolist())
conf=probs.max(1);use=conf>=.7
report={'task':'Lumina exact operation and structured context-binding error triage only','labels':labels,'parameter_count':int(sum(p.size for p in params)),'sizes':{k:len(data[k]) for k in ('train','dev','test')},'family_counts':{k:len(set(r['family'] for r in data[k])) for k in ('train','dev','test')},'label_counts':{k:np.bincount(y,minlength=2).tolist() for k,y in [('train',Y),('dev',U),('test',W)]},'best_dev_epoch':best[2],'curve':curve,'test':scores(W,pred),'majority_baseline':scores(W,np.full_like(W,maj)),'confidence_at_0_7':{'accepted':int(use.sum()),'total':len(W),'accuracy':float((pred[use]==W[use]).mean()) if use.any() else None,'false_pass':int(((pred==1)&(W==0)&use).sum())},'examples':[{'version':r['version'],'family':r['family'],'kind':r['kind'],'prompt':r['prompt'],'context':r.get('context',''),'output':r['output'],'reference':r['reference'],'actual':labels[r['label']],'predicted':labels[int(p)],'confidence':float(c)} for r,p,c in zip(data['test'],pred,conf)],'constraints':'Labels inherited from actual exact-match tests; do not imply conversational semantic quality. Reference never enters model features. Later V18 disjoint prompt wording templates and binding families; all versions are correlated synthetic audit types. No free-chat or Uria learned component. Score is uncalibrated. No output executed.'}
Path('lumina_critic_metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
np.savez_compressed('lumina_critic_weights.npz',A=A,B=B,C=C,E=E)
print(json.dumps({k:v for k,v in report.items() if k not in ('curve','examples')},indent=2))
