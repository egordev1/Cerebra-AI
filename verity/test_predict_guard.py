import json,subprocess
from pathlib import Path
from predict_lexia import predict
BASE=Path(__file__).parent
weights=BASE/'lexia_critic_weights.npz'
invalid=[{'prompt':'Удачи от Элифа','output':'','language':'unknown'},{'prompt':'anything','output':'    ','language':'cpp'},{'prompt':'hi','output':'return 1','language':'rust'},{'prompt':'','output':'return 1','language':'python'},{}]
expected=['missing_generated_code','missing_generated_code','unsupported_language','missing_prompt','missing_generated_code']
# A missing weights path proves the all-invalid case bypasses scoring/weight loading.
result=predict(invalid,BASE/'does-not-exist.npz')
assert [x['reason'] for x in result]==expected
assert all(x['prediction']=='out_of_scope' and x['raw_prediction'] is None and x['score'] is None and x['probabilities'] is None and x['scored'] is False and x['requires_actual_tests'] and not x['auto_deploy'] for x in result)
print('PASS: 5 invalid inputs bypass missing weights entirely')
rows=json.loads((BASE/'lexia_rows.json').read_text());audit=json.loads((BASE/'critic_metrics.json').read_text())['examples']
b={(r['version'],r['family'],r['prompt'],r['output']):r for r in rows}
inp=[b[(r['version'],r['family'],r['prompt'],r['output'])] for r in audit]
res=predict(inp,weights)
assert all(x['raw_prediction']==a['predicted'] and abs(x['score']-a['confidence'])<1e-5 for x,a in zip(res,audit))
assert all(x['requires_actual_tests'] and not x['auto_deploy'] for x in res)
print('PASS: 60/60 historical valid predictions and scores unchanged')
mixed=predict([invalid[0],inp[0],invalid[2],inp[-1]],weights)
assert [mixed[0]['reason'],mixed[2]['reason']]==[expected[0],expected[2]]
assert mixed[1]['raw_prediction']==res[0]['raw_prediction'] and abs(mixed[1]['score']-res[0]['score'])<1e-5
assert mixed[3]['raw_prediction']==res[-1]['raw_prediction'] and abs(mixed[3]['score']-res[-1]['score'])<1e-5
print('PASS: mixed valid/invalid batch order and valid predictions preserved')
print(json.dumps(result[0],ensure_ascii=False,indent=2))
