import json
from pathlib import Path
from predict_hidi_v03 import predict
p=Path(__file__).parent
rows=json.loads((p/'lumina_v03_rows.json').read_text())['test'];report=json.loads((p/'Hidi-v03-metrics.json').read_text())['examples']
x=predict(rows,p/'Hidi-v03-lumina-weights.npz')
assert len(x)==84 and all(abs(a['score']-max(b['v03']))<1e-5 and a['raw_prediction']==('failure' if b['v03'][0]>=b['v03'][1] else 'pass') for a,b in zip(x,report))
assert all(a['requires_actual_tests'] and not a['auto_deploy'] and a['prediction']!='pass' for a in x)
assert sum(a['prediction']=='suspected_failure' for a in x)==38
assert all(r['label']==0 for a,r in zip(x,rows) if a['prediction']=='suspected_failure')
invalid=predict([{'kind':'free','prompt':'Удачи от Элифа','output':''},{'kind':'rubq','prompt':'Текст','output':'Ответ'},{'kind':'operation','prompt':'?','output':''}],p/'missing.npz')
assert all(a['prediction']=='out_of_scope' and a['score'] is None for a in invalid)
print('PASS: 84/84 actual predictions reproduced, 38 confirmed errors flagged, no false certification')
print('PASS: 3 unsupported inputs bypass missing weights entirely')
for wanted in ['suspected_failure','needs_verified_test']:
 i=next(i for i,(r,a) in enumerate(zip(rows,x)) if r['label']==0 and a['prediction']==wanted)
 row=rows[i].copy()
 before=x[i]
 row['verified_evidence']={'verified':True,'source':'Actual Lumina V20 exact audit, historical report','criteria':'exact_match','reference':row['reference'],'label':row['label']}
 ans=predict([row],p/'Hidi-v03-lumina-weights.npz')[0]
 assert 'ожидалось' in ans['explanation'] and abs(ans['score']-before['score'])<1e-5
 print(json.dumps({'prompt':row['prompt'],'actual_output':row['output'],'expected':row['reference'],'hidi':ans},ensure_ascii=False))
 # Reference cannot influence neural prediction; a false supplied claim stays an evidence-provider claim.
 row['reference']='fake';row['label']=1;row['verified_evidence']={'verified':False,'source':'untrusted'}
 after=predict([row],p/'Hidi-v03-lumina-weights.npz')[0]
 assert abs(after['score']-before['score'])<1e-5 and 'Недостаточно' in after['explanation']
print('PASS: unverified reference/label do not change scores and cannot produce grounded explanation')
