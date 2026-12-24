"""Fixed bilingual grammar; model attributes only, no output forcing."""
import numpy as np
CLASSES=('cabin','townhouse','tower','pavilion')
RU=('домик','таунхаус','башня','павильон')
def plan_attrs(p):
 p=np.asarray(p)
 if p.shape[-1]!=18 or np.any(~np.isin(p[...,3],[1,2])): raise ValueError('missing or invalid main roof')
 return np.stack((p[...,3]-1,(p[...,2]!=0).astype(np.int64)),axis=-1).astype(np.int64)
def absolute_attrs(a):
 a=np.asarray(a)
 if a.shape[-2:]!=(18,12) or np.any(a[...,3,0]<=0): raise ValueError('missing main roof')
 return np.stack(((a[...,3,11]>0).astype(np.int64),(a[...,2,0]>0).astype(np.int64)),axis=-1)
def format_prompt(c,r,a,language='en'):
 if c not in range(4) or r not in range(2) or a not in range(2) or (c==3 and a): raise ValueError('unsupported combination')
 if language=='en': return f'{CLASSES[c]} with {("flat","gable")[r]} roof {("without","with")[a]} annex'
 if language=='ru': return f'{RU[c]} с {("плоской","двускатной")[r]} крышей {("без пристройки","и пристройкой")[a]}'
 raise ValueError('unsupported language')
def parse_prompt(s):
 if not isinstance(s,str): raise ValueError('expected text')
 s=' '.join(s.casefold().strip().split())
 for c in range(4):
  for r in range(2):
   for a in range(2):
    if c==3 and a: continue
    for lang in ('en','ru'):
     if s==format_prompt(c,r,a,lang): return c,r,a
 raise ValueError('unsupported exact phrase')
