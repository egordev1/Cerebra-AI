import json,re,hashlib
from pathlib import Path
import sys
src=Path(sys.argv[1] if len(sys.argv)>1 else ".")
def norm(s):return re.sub(r'\s+',' ',str(s).strip().lower())
def assignments(prompt,code):
 assert code in prompt, 'code not identical'
 suffix=prompt.split(code,1)[1]
 return [int(v) for v in re.findall(r'\b[a-zA-Z_]\w*\s*=\s*(-?\d+)\b',suffix)]
def lexia_pair_gate(report):
 rows=[]
 for x in report['rows']:
  same=assignments(x['original_prompt'],x['code'])==x['input']==assignments(x['swapped_prompt'],x['code'])
  # independent exact string check, no code executed; expected is from actual native audit
  op=norm(x['original_raw'])==norm(x['expected']);sp=norm(x['swapped_raw'])==norm(x['expected'])
  assert op==x['original_correct'] and sp==x['swapped_correct']
  rows.append({'same_code_inputs':same,'original_pass':op,'swapped_pass':sp,'paired_gate_pass':same and op and sp,'expected':x['expected'],'original_answer':x['original_raw'],'swapped_answer':x['swapped_raw'],'original_prompt':x['original_prompt'],'swapped_prompt':x['swapped_prompt']})
 return {'total':len(rows),'same_code_inputs':sum(x['same_code_inputs'] for x in rows),'original_pass':sum(x['original_pass'] for x in rows),'swapped_pass':sum(x['swapped_pass'] for x in rows),'paired_gate_pass':sum(x['paired_gate_pass'] for x in rows),'original_only_false_generalization':sum(x['original_pass'] and not x['paired_gate_pass'] for x in rows),'requires_actual_tests':True,'auto_deploy':False,'rows':rows}
def lumina_pair_gate(report):
 rows=[]
 for x in report['rows']:
  # Only question sentence remains identical. Counterfactual answer differs by construction.
  q1=x['prompt_original'].split('Вопрос:',1)[-1];q2=x['prompt_swapped'].split('Вопрос:',1)[-1]
  same=q1==q2 and norm(x['actual'])!=norm(x['changed'])
  both=x['original_exact'] and x['swapped_exact']
  assert both==x['both_exact']
  rows.append({'same_question_different_reference':same,'original_pass':x['original_exact'],'swapped_pass':x['swapped_exact'],'rank_both':x['both_rank'],'paired_gate_pass':same and both,'expected_original':x['actual'],'expected_changed':x['changed'],'actual_original':x['original']['text'],'actual_changed':x['swapped']['text'],'question':q1})
 return {'total':len(rows),'same_question_different_reference':sum(x['same_question_different_reference'] for x in rows),'original_pass':sum(x['original_pass'] for x in rows),'swapped_pass':sum(x['swapped_pass'] for x in rows),'rank_both':sum(x['rank_both'] for x in rows),'paired_gate_pass':sum(x['paired_gate_pass'] for x in rows),'rank_only_false_generalization':sum(x['rank_both'] and not x['paired_gate_pass'] for x in rows),'requires_actual_tests':True,'auto_deploy':False,'rows':rows}
l=json.load(open(src/'Lexia-24h-stage1-swapped-language-audit.json'))
u=json.load(open(src/'lumina-v20-report.json'))['diagnostic']
a=lexia_pair_gate(l);b=lumina_pair_gate(u['swap_audit'])
result={'lexia_stage1':a,'lumina_V20_swap':b,'lumina_RuBQ_outside_scope':{'total':u['rubq_audit']['count']+u['rubq_followup_audit']['count'],'exact':u['rubq_audit']['exact']+u['rubq_followup_audit']['exact'],'prediction':'out_of_scope_no_learned_score','reason':'new QA source not trained by narrow critic'},'limits':'Deterministic check of existing verified audit, not learned prediction. Exact reports and paired checks mandatory, no generated code executed.'}
assert a['same_code_inputs']==32 and a['original_pass']==32 and a['swapped_pass']==0 and a['paired_gate_pass']==0
assert b['total']==37 and b['paired_gate_pass']==0 and b['rank_both']==3
Path('Hidi-v03-paired-audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
for k,v in result.items():
 print(k,{a:b for a,b in v.items() if a!='rows'} if isinstance(v,dict) else v)
