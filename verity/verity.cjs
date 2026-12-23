/**
 * Synthesis Hidi 0.1 (formerly Verity): conservative, read-only report critic.
 * No generated code execution, network, model writes, deployment or tool calls.
 * Input JSON: {model, version, run_id, report}; report uses emitted report schema.
 * Rule evidence is not a causal diagnosis or a learned model.
 */
function get(o,p){return p.split(".").reduce((v,k)=>v!=null&&Object.prototype.hasOwnProperty.call(v,k)?v[k]:undefined,o)}
function count(n,d){return Number.isSafeInteger(n)&&Number.isSafeInteger(d)&&d>0&&n>=0&&n<=d}
function crit(input){
 const r=input.report||{}, m=input.model, out={model:m,version:input.version,run_id:input.run_id,metrics:[],findings:[],recommendations:[],decision:"insufficient_evidence",auto_deploy:false}, flags=new Set();
 const emit=(type,evidence,rec)=>{if(!flags.has(type)){flags.add(type);out.findings.push({type,evidence});out.recommendations.push(rec)}};
 const ratio=(id,bn,bd,an,ad,scope="direct")=>{
  if(!count(bn,bd)||!count(an,ad)){out.metrics.push({id,status:"missing_or_invalid",scope});return}
  if(bd!==ad){out.metrics.push({id,status:"incomparable_denominator",scope,baseline:[bn,bd],after:[an,ad]});emit("incomparable","Same-count comparison unavailable: "+id,"Re-run identical prompts and test suite.");return}
  let delta=an-bn;out.metrics.push({id,status:"comparable",scope,baseline:[bn,bd],after:[an,ad],delta});return delta;
 };
 const metric=(id,base,after,n,d,s)=>ratio(id,get(base,n),get(base,d),get(after,n),get(after,d),s);
 const low=(id,b,a,min)=>{if(Number.isFinite(b)&&b>=0&&Number.isFinite(a)&&a>=0){out.metrics.push({id,status:"comparable",scope:"teacher_forced_loss",baseline:b,after:a,delta:a-b});if(a<b-min)emit("loss_not_quality",id+" decreased","Check actual generated replies on held-out prompts; likelihood alone is not answer correctness.")}};
 if(m==="Lumina"){
  const b=r.baseline_v14||{}, a=r.candidate||r.diagnostic||{};
  let bind=metric("exact_binding",b,a,"binding_audit.exact","binding_audit.count");
  let operations=metric("operations",b,a,"instruction_audit.operation.exact","instruction_audit.operation.count");
  let natural=metric("natural_binding",b,a,"natural_binding_audit.lexical_pass","natural_binding_audit.count");
  let relevant=metric("ranking",b,a,"relevance_audit.correct","relevance_audit.count","preference_proxy");
  if(Number.isInteger(get(a,"free.fresh_audit"))&&get(a,"free.fresh_audit")===get(b,"free.fresh_audit"))emit("free_dialog_stalled","fresh_audit raw pass count unchanged: "+get(a,"free.fresh_audit"),"Keep independent real dialogue audit; vary language foundation and prompt-response grounding rather than repeat training on memorized templates.");
  if(count(get(a,"natural_binding_audit.lexical_pass"),get(a,"natural_binding_audit.count"))&&get(a,"natural_binding_audit.lexical_pass")===0)emit("natural_context_failure","Natural context audit: zero correct","Test paired real turns with changed names/colors and exact carry-over; keep independent context gates.");
  if(relevant<0)emit("prompt_relevance_regression","Heldout response ranking decreased","Inspect same-question alternate answers with held-out judgments; ranking is not proof of actual reply quality.");
  if(bind<0||operations<0||natural<0)emit("skill_regression","Exact binding, operations or natural context regressed","Retain best earlier checkpoint and replay skills before promotion.");
  low("human_dialog_nll",get(b,"extended_audit.dialog_nll"),get(a,"extended_audit.dialog_nll"),0.01);
  if(!r.candidate||r.final_gate!==true){out.decision="retain_previous";emit("not_promoted","No explicit passing candidate gate in report","Keep production unchanged; manual review required.");}else out.decision="manual_review";
 } else if(m==="Uria"){
  const b=get(r,"shape_diagnostics.before.all"),a=get(r,"shape_diagnostics.after.all");
  let d=metric("shape",b,a,"all_three","count");
  let c=metric("color",b,a,"color_ok","count");let p=metric("position",b,a,"position_ok","count");
  let h=metric("heldout_shapes",get(r,"shape_diagnostics.before.heldout-combo"),get(r,"shape_diagnostics.after.heldout-combo"),"all_three","count");
  let o=metric("object_template",get(r,"object_template_diagnostics.before.all"),get(r,"object_template_diagnostics.after.all"),"both","n","pixel_proxy");
  let icon=metric("icon_template",get(r,"icon_diagnostics.before"),get(r,"icon_diagnostics.after"),"source_disjoint_class_position_proxy","count","pixel_proxy");
  if(c<0||p<0)emit("conditioning_regression","Color or position accuracy decreased","Check separately labeled color/position prompts and preserve earlier conditioning.");
  if(d<0||h<0)emit("geometry_regression","Shape or held-out shape accuracy decreased","Use independently scored native-resolution dev samples and prior geometry anchor; test same seeds.");
  if(o<0)emit("old_object_regression","Object pixel proxy fell","Check actual side-by-side images and retain strong old-object replay.");
  if(icon!==undefined&&icon<=0)emit("novel_object_stalled","Novel icon similarity did not improve","Change data/object-condition representation and validate genuine new prompts visually.");
  if(o!==undefined||icon!==undefined)emit("proxy_not_semantics","Object/icon metric compares pixels/templates, not recognition","Request independent human review on raw images; do not call proxy hits visually correct.");
  if(get(r,"config.resolution")===128)emit("resolution_not_quality","Native 128 pixels recorded","Compare native 64 vs 128 on same prompt and seed, judge visual quality separately from resolution.");
  out.decision=out.metrics.some(x=>x.status==="comparable")?"manual_visual_review":"insufficient_evidence";
 } else if(m==="Lexia"){
  const b=r.baseline||{},a=r.heldout||{};
  let old=metric("frozen",b,a,"frozen.passed","frozen.total");
  let fresh=metric("fresh",b,a,"fresh.passed","fresh.total");
  let novel=metric("novel_ast",b,a,"fresh.by_kind.unseen_family.passed","fresh.by_kind.unseen_family.total");
  let compil=metric("compiled",b,a,"fresh.compiled","fresh.total");
  let strong=metric("strong_fresh",b,a,"strong_fresh.passed","strong_fresh.total");
  let trace=metric("trace_fresh",b,a,"trace_fresh.passed","trace_fresh.total");
  if(count(get(a,"fresh.by_kind.unseen_family.passed"),get(a,"fresh.by_kind.unseen_family.total"))&&get(a,"fresh.by_kind.unseen_family.passed")===0)emit("novel_ast_failure","Zero unseen AST families solved","Teach execution semantics with counterexamples, then synthesis; separate literal copy from novel logic.");
  if(fresh>0&&novel===0)emit("simple_not_general","Fresh count rose without novel AST gain","Report known-family literal variants separately from unfamiliar task structures.");
  if(compil<0||old<0)emit("syntax_or_retention_regression","Compilation or prior-suite pass count fell","Preserve best checkpoint; test syntax and semantic correctness independently.");
  if(r.supplied_prefix_diagnostic)emit("supplied_prefix_not_standalone","Signature was provided externally in a separate diagnostic","Do not claim standalone code generation; apply discriminator tests to nominal matches.");
  if(strong===undefined)emit("adversarial_test_missing","No comparable strengthened candidate tests","Preserve historical suite and augment with boundary cases, mutation checks and actual native counterexamples.");
  if(trace!==undefined&&count(get(a,"trace_fresh.passed"),get(a,"trace_fresh.total"))&&get(a,"trace_fresh.passed")===0)emit("plan_format_failure","No valid plan+code tasks solved","Remove mandatory plan format if it harms execution; independently assess code.");
  if(!r.gates||Object.keys(r.gates).length===0||Object.values(r.gates).some(x=>x!==true)){out.decision="retain_previous";emit("not_promoted","One or more candidate gates absent/failed","Keep prior checkpoint; do not deploy.");}else out.decision="manual_review";
 } else {emit("unsupported_model","Unknown model name","Provide a supported schema.");}
 if(!out.metrics.some(x=>x.status==="comparable"))out.decision="insufficient_evidence";
 return out;
}
module.exports={crit};
if(require.main===module){
 let s=require("fs").readFileSync(0,"utf8");let x=JSON.parse(s);console.log(JSON.stringify(Array.isArray(x)?x.map(crit):crit(x),null,2));
}
