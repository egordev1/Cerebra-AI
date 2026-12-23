"""Synthesis Hidi 0.3. Read-only exact-task critic; not a conversational model."""
import json,argparse,re,hashlib
from pathlib import Path
import numpy as np
labels=['failure','pass']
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

def explain_verified(row,evidence):
 # Caller owns verification. The text below reports the supplied evidence; it does not invent a reference.
 if not isinstance(evidence,dict) or evidence.get('verified') is not True or not isinstance(evidence.get('source'),str) or not evidence['source'].strip() or not isinstance(evidence.get('reference'),str) or evidence.get('criteria')!='exact_match' or evidence.get('label') not in (0,1):
  return "Недостаточно подтверждённых данных: требуется независимая проверка ответа."
 ref=evidence['reference'];out=row.get('output','')
 if evidence['label']==1:return f"По переданной точной проверке ответ «{out}» засчитан. Это не оценка свободного диалога."
 category="Проверь привязку к указанной записи/предыдущему контексту." if row.get('kind')=='binding' else "Проверь выполнение указанной операции."
 return f"По переданной точной проверке ожидалось «{ref}», но Lumina ответила «{out}». {category}"
def guard(row):
 if not isinstance(row,dict):return 'input_not_object'
 if row.get('kind') not in ('operation','binding'):return 'unsupported_task'
 if not isinstance(row.get('prompt'),str) or not row['prompt'].strip():return 'missing_prompt'
 if not isinstance(row.get('output'),str) or not row['output'].strip():return 'missing_generated_answer'
 if not isinstance(row.get('context',''),str):return 'invalid_context'
 return None
def predict(rows,weights,threshold=.8):
 result=[None]*len(rows);valid=[]
 for i,row in enumerate(rows):
  reason=guard(row)
  if reason:
   result[i]={'prediction':'out_of_scope','raw_prediction':None,'score':None,'reason':reason,'scored':False,'explanation':'Этот тип запроса не поддерживается обученным критиком. Нужна отдельная проверка.','requires_actual_tests':True,'auto_deploy':False}
  else: valid.append(i)
 if valid:
  w=np.load(weights,allow_pickle=False)
  X=np.stack([features(rows[i]) for i in valid]);h=np.maximum(X@w['A']+w['B'],0);y=h@w['C']+w['E'];y-=y.max(1,keepdims=True);q=np.exp(y);q/=q.sum(1,keepdims=True)
  for j,prob in zip(valid,q):
   i=int(prob.argmax());v=float(prob.max());row=rows[j]
   state='suspected_failure' if i==0 and v>=threshold else 'needs_verified_test'
   # Dev-selected pass threshold >1: no model result is ever promoted to a pass.
   result[j]={'prediction':state,'raw_prediction':labels[i],'score':v,'probabilities':dict(zip(labels,map(float,prob))),'explanation':explain_verified(row,row.get('verified_evidence')),'requires_actual_tests':True,'auto_deploy':False}
 return result
if __name__=='__main__':
 import sys
 p=argparse.ArgumentParser(description='Synthesis Hidi 0.2 exact-task critic');p.add_argument('--weights',default=str(Path(__file__).with_name('Hidi-v03-lumina-weights.npz')));p.add_argument('--threshold',type=float,default=.8);a=p.parse_args()
 data=json.load(sys.stdin);rows=data if isinstance(data,list) else [data];result=predict(rows,a.weights,a.threshold)
 print(json.dumps(result if isinstance(data,list) else result[0],ensure_ascii=False,indent=2))

