const fs=require("fs"),path=require("path"),crypto=require("crypto"),assert=require("assert");
const L=require("./live-engine.js");
const dir=path.join(__dirname,"live"),manifest=JSON.parse(fs.readFileSync(path.join(dir,"manifest.json")));
const ref=JSON.parse(fs.readFileSync(path.join(__dirname,"reference.json")));
const sha=b=>crypto.createHash("sha256").update(b).digest("hex");
const bin=Buffer.concat(manifest.chunks.map(c=>{
 const b=fs.readFileSync(path.join(dir,c.file));assert.equal(b.length,c.bytes);assert.equal(sha(b),c.sha256);return b;
}));assert.equal(sha(bin),manifest.binary_sha256);
const tokFile=fs.readFileSync(path.join(dir,manifest.tokenizer.file));assert.equal(sha(tokFile),manifest.tokenizer.sha256);
const tok=new L.ByteBPE(JSON.parse(tokFile));
const model=new L.Engine(L.tensors(manifest,bin.buffer.slice(bin.byteOffset,bin.byteOffset+bin.byteLength)),tok);
let maxLogitError=0,maxProbabilityError=0,count=0,all=[];
for(const p of ref.tokenizer_probes)assert.deepEqual(tok.encode(p.text),p.ids);
for(const c of ref.cases){
 let t=performance.now(),state=model.state(),logits;
 const ids=[L.USER,...tok.encode(c.prompt),L.BOT];assert.deepEqual(ids,c.prompt_ids);
 for(const id of ids)logits=model.forward(id,state);
 const answer=[];
 for(const s of c.steps){
  for(let i=0;i<logits.length;i++)maxLogitError=Math.max(maxLogitError,Math.abs(logits[i]-s.logits[i]));
  const d=model.distribution(logits);
  assert.equal(d.chosen,s.chosen,c.prompt);
  assert.deepEqual(d.top5.map(x=>x.id),s.top5,c.prompt);
  for(let i=0;i<5;i++)maxProbabilityError=Math.max(maxProbabilityError,Math.abs(d.top5[i].probability-s.probs[i]));
  count++;
  if(d.chosen===L.END)break;
  answer.push(d.chosen);logits=model.forward(d.chosen,state);
 }
 all.push({prompt:c.prompt,answer:tok.decode(answer),steps:c.steps.length,ms:Math.round(performance.now()-t)});
}
assert(maxLogitError<1e-3,"Torch logits differ");
assert(maxProbabilityError<1e-4,"Torch probabilities differ");
console.log(JSON.stringify({checkpoint:manifest.weights_sha256,steps:count,maxLogitError,maxProbabilityError,tokenizerProbes:ref.tokenizer_probes.length,results:all,rssMiB:Math.round(process.memoryUsage().rss/2**20)},null,2));
