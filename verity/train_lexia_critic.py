import json, hashlib, re, math
from pathlib import Path
import numpy as np
labels=['compile_fail','semantic_fail','pass']
rows=json.loads(Path('lexia_rows.json').read_text())
D=768
def bucket(s):return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8],'big')
def group(s):return bucket('verity-family-v1:'+s)%10
def canon(s):return re.sub(r'\b\d+\b','N',re.sub(r'\s+',' ',s.lower())).strip()
# Whole family and later version holdout; no shared prompt (normalized numeric constants)
train=[r for r in rows if r['version'] in ('V9','V10','V11') and group(r['family'])<6]
dev=[r for r in rows if r['version']=='V12' and 6<=group(r['family'])<8]
test=[r for r in rows if r['version']=='V13' and group(r['family'])>=8]
# Deduplicate same prompt+output per split; exclude exact normalized prompt shared across sets.
def dedup(a,exclude):
 out=[];seen=set()
 for r in a:
  key=(r['language'],canon(r['prompt']),r['output'])
  if canon(r['prompt']) in exclude or key in seen:continue
  out.append(r);seen.add(key)
 return out
train=dedup(train,set())
dev=dedup(dev,{canon(r['prompt']) for r in train})
test=dedup(test,{canon(r['prompt']) for r in train+dev})
assert not(set(r['family'] for r in train)&set(r['family'] for r in dev+test))
assert not(set(r['family'] for r in dev)&set(r['family'] for r in test))
assert not(set(canon(r['prompt']) for r in train+dev)&set(canon(r['prompt']) for r in test))
def features(r):
 # Only raw prompt, output, language. No expected code, test cases or compiler verdict features.
 x=np.zeros(D,np.float32)
 for role,text in [('q',r['prompt']),('a',r['output'])]:
  text=re.sub(r'\s+',' ',text.lower())
  for n in (2,3,4):
   for i in range(len(text)-n+1):
    h=bucket(role+text[i:i+n])
    x[h%(D-20)]+=1 if ((h>>20)&1) else -1
 x[:D-20] /= max(1,np.linalg.norm(x[:D-20]))
 q=r['prompt'];s=r['output'];a=set(re.findall(r'\b\d+\b',q));b=set(re.findall(r'\b\d+\b',s))
 # Bounded structural features, not test outcome.
 vals=[len(q)/512,len(s)/512,s.count('(')/10,s.count(')')/10,s.count('{')-s.count('}'),s.count('(')-s.count(')'),s.count('return')/4,s.count(';')/4,len(a&b)/max(1,len(a)),len(b-a)/10,float('return' in s),float(s.rstrip().endswith('}')),float(r['language']=='cpp'),float(r['language']=='csharp'),float(r['language']=='python'),s.count('&&')/5,s.count('||')/5,s.count('?')/5,s.count('%')/5,s.count('=')/10]
 x[-20:]=np.clip(vals,-2,2)
 return x
def matrix(a):return np.stack([features(r) for r in a]),np.array([labels.index(r['label']) for r in a],np.int64)
X,Y=matrix(train);V,U=matrix(dev);T,W=matrix(test)
rng=np.random.default_rng(42);hidden=32
A=(rng.normal(size=(D,hidden))*0.06).astype('float32');B=np.zeros(hidden,'float32');C=(rng.normal(size=(hidden,3))*0.12).astype('float32');E=np.zeros(3,'float32')
params=[A,B,C,E];m=[np.zeros_like(p) for p in params];v=[np.zeros_like(p) for p in params];step=0
def run(x):
 z=x@A+B;h=np.maximum(z,0);logits=h@C+E;logits-=logits.max(axis=1,keepdims=True);p=np.exp(logits);p/=p.sum(1,keepdims=True);return z,h,p
def loss(x,y):return float(-np.log(np.clip(run(x)[2][np.arange(len(y)),y],1e-8,1)).mean())
curve=[];best=(1e9,None,0)
for epoch in range(1,61):
 for ii in np.array_split(rng.permutation(len(Y)),math.ceil(len(Y)/32)):
  x=X[ii];y=Y[ii];z,h,p=run(x);d=p.copy();d[np.arange(len(y)),y]-=1;d/=len(y);dh=(d@C.T)*(z>0)
  grads=[x.T@dh,dh.sum(0),h.T@d,d.sum(0)];step+=1
  for k,(w,g) in enumerate(zip(params,grads)):
   g=g+1e-4*w;m[k]=.9*m[k]+.1*g;v[k]=.999*v[k]+.001*g*g
   w-=.002*(m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1e-8)
 tl,dl=loss(X,Y),loss(V,U);curve.append({'epoch':epoch,'train_loss':tl,'dev_loss':dl})
 if dl<best[0]:best=(dl,[p.copy() for p in params],epoch)
for p,z in zip(params,best[1]):p[:]=z
probs=run(T)[2];pred=probs.argmax(1);maj=np.bincount(Y,minlength=3).argmax()
def scores(y,p):
 cm=np.zeros((3,3),int)
 for a,b in zip(y,p):cm[a,b]+=1
 precision=[];recall=[];f1=[]
 for i in range(3):
  pp=cm[i,i]/max(1,cm[:,i].sum());rr=cm[i,i]/max(1,cm[i,:].sum());precision.append(pp);recall.append(rr);f1.append(2*pp*rr/max(1e-12,pp+rr))
 return dict(accuracy=float((y==p).mean()),precision=precision,recall=recall,macro_f1=float(np.mean(f1)),confusion=cm.tolist())
conf=probs.max(1);use=conf>=.7
report={'task':'Lexia error triage only','labels':labels,'parameter_count':int(sum(p.size for p in params)),'sizes':{k:len(a) for k,a in [('train',train),('dev',dev),('test',test)]},'family_counts':{k:len(set(r['family'] for r in a)) for k,a in [('train',train),('dev',dev),('test',test)]},'label_counts':{k:np.bincount(y,minlength=3).tolist() for k,y in [('train',Y),('dev',U),('test',W)]},'best_dev_epoch':best[2],'curve':curve,'test':scores(W,pred),'majority_baseline':scores(W,np.full_like(W,maj)),'confidence_at_0_7':{'accepted':int(use.sum()),'total':len(W),'accuracy':float((pred[use]==W[use]).mean()) if use.any() else None},'examples':[{'version':r['version'],'family':r['family'],'prompt':r['prompt'],'output':r['output'],'actual':r['label'],'predicted':labels[int(p)],'confidence':float(c)} for r,p,c in zip(test,pred,conf)],'constraints':'No model output executed. Labels inherited from actual native historical suites, may contain weak-test false positives. Classification is a triage prediction, not a proof of correctness. Later V13 and family-disjoint holdout; small highly correlated synthetic scalar tasks, not general code. No Lumina/Uria neural component due lack of independent row labels here.'}
Path('critic_metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
np.savez_compressed('lexia_critic_weights.npz',A=A,B=B,C=C,E=E)
print(json.dumps({k:v for k,v in report.items() if k not in ('curve','examples')},indent=2))
