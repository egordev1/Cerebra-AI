"""Predict Lexia error class from raw prompt/code only (no execution)."""
import argparse,json,hashlib,re
from pathlib import Path
import numpy as np
labels=['compile_fail','semantic_fail','pass']
D=768
def bucket(s):return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8],'big')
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
def invalid_reason(row):
 if not isinstance(row,dict): return "input_not_object"
 if not isinstance(row.get('output'),str) or not row['output'].strip(): return "missing_generated_code"
 if row.get('language') not in ('cpp','csharp','python'): return "unsupported_language"
 if not isinstance(row.get('prompt'),str) or not row['prompt'].strip(): return "missing_prompt"
 return None

def predict(rows,weights,threshold=.7):
 result=[None]*len(rows);valid=[]
 for i,row in enumerate(rows):
  reason=invalid_reason(row)
  if reason is not None:
   result[i]={'prediction':'out_of_scope','raw_prediction':None,'score':None,'probabilities':None,'reason':reason,'scored':False,'requires_actual_tests':True,'auto_deploy':False}
  else: valid.append(i)
 # All invalid input returns without opening weights or calculating feature vectors.
 if valid:
  w=np.load(weights,allow_pickle=False)
  X=np.stack([features(rows[i]) for i in valid]);h=np.maximum(X@w['A']+w['B'],0);y=h@w['C']+w['E'];y-=y.max(1,keepdims=True);q=np.exp(y);q/=q.sum(1,keepdims=True)
  for j,prob in zip(valid,q):
   i=int(prob.argmax());v=float(prob.max());result[j]={'prediction':labels[i] if v>=threshold else 'uncertain','raw_prediction':labels[i],'score':v,'probabilities':dict(zip(labels,map(float,prob))),'requires_actual_tests':True,'auto_deploy':False}
 return result

if __name__=='__main__':
 import sys
 p=argparse.ArgumentParser(description="Synthesis Hidi - read-only Lexia error critic");p.add_argument('--weights',default=str(Path(__file__).with_name('lexia_critic_weights.npz')));p.add_argument('--threshold',type=float,default=.7);a=p.parse_args()
 data=json.load(sys.stdin);rows=data if isinstance(data,list) else [data];result=predict(rows,a.weights,a.threshold)
 print(json.dumps(result if isinstance(data,list) else result[0],indent=2))
