import json
from pathlib import Path
from predict_lumina import predict,explain_verified
p=Path(__file__).parent
rows=json.loads((p/'lumina_rows.json').read_text())['test'];report=json.loads((p/'lumina_critic_metrics.json').read_text())['examples']
x=predict(rows,p/'lumina_critic_weights.npz')
assert len(x)==84 and all(a['raw_prediction']==b['predicted'] and abs(a['score']-b['confidence'])<1e-5 for a,b in zip(x,report))
assert all(a['requires_actual_tests'] and not a['auto_deploy'] and a['prediction']!='pass' for a in x)
assert all('Недостаточно подтверждённых' in a['explanation'] for a in x)
invalid=predict([{'kind':'free','prompt':'Удачи от Элифа','output':''},{'kind':'operation','prompt':'?','output':''}],p/'missing.npz')
assert all(a['prediction']=='out_of_scope' and a['score'] is None for a in invalid)
print('PASS: 84/84 historical valid predictions/scores unchanged; no success certification')
print('PASS: unsupported or empty input bypasses weights entirely')
for wanted in [('failure','failure'),('pass','failure')]:
 i=next(i for i,t in enumerate(report) if (t['predicted'],t['actual'])==wanted)
 row=rows[i].copy();t=report[i];row['verified_evidence']={'verified':True,'source':'Actual Lumina V18 exact audit, historical report','criteria':'exact_match','reference':row['reference'],'label':row['label']}
 ans=predict([row],p/'lumina_critic_weights.npz')[0]
 assert 'ожидалось' in ans['explanation']
 print(json.dumps({'prompt':row['prompt'],'actual_output':row['output'],'expected':row['reference'],'hidi':ans},ensure_ascii=False,indent=2))
