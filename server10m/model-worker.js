/* Own Lumina weights only. No outbound network or executable model files. */
"use strict";
const fs=require("fs"),path=require("path"),crypto=require("crypto"),{parentPort,workerData}=require("worker_threads");
const L=require("./live-engine.js");
const sha=b=>crypto.createHash("sha256").update(b).digest("hex");
const isHash=s=>typeof s==="string"&&/^[a-f0-9]{64}$/.test(s);
const pause=()=>new Promise(r=>setImmediate(r));
const fatalText=new TextDecoder("utf-8",{fatal:true,ignoreBOM:true});
function asset(dir,name){
 if(typeof name!=="string"||!/^[-a-zA-Z0-9_.]+$/.test(name)||name==="."||name==="..")throw new Error("Invalid model asset name");
 const p=path.join(dir,name);
 const st=fs.lstatSync(p);if(!st.isFile()||st.isSymbolicLink())throw new Error("Asset is not a regular file");
 return p;
}
function checked(dir,name,bytes,digest){
 const p=asset(dir,name);
 if(fs.statSync(p).size!==bytes||!isHash(digest))throw new Error("Asset size or hash invalid");
 const data=fs.readFileSync(p);if(sha(data)!==digest)throw new Error("Asset checksum mismatch");return data;
}
function load({dir,manifestHash,weightsHash}){
 if(!isHash(manifestHash)||!isHash(weightsHash))throw new Error("Missing pinned model hashes");
 const p=asset(dir,"manifest.json");
 if(fs.statSync(p).size>150000)throw new Error("Manifest is too large");
 const bytes=fs.readFileSync(p);
 if(sha(bytes)!==manifestHash)throw new Error("Manifest does not match pinned hash");
 const m=JSON.parse(fatalText.decode(bytes));
 if(m.format!=="lumina10m-live-f32-v1"||!L.configOK(m.config)||m.parameters!==10105920||
    m.weights_bytes!==40423680||m.weights_sha256!==weightsHash||!isHash(m.binary_sha256)||
    !isHash(m.checkpoint_file_sha256)||!m.tokenizer||!isHash(m.tokenizer.sha256)||
    !Array.isArray(m.chunks)||m.chunks.length<5||m.chunks.length>20)throw new Error("Unexpected model manifest");
 const buffer=new ArrayBuffer(m.weights_bytes),destination=Buffer.from(buffer);
 let offset=0;const filenames=new Set();
 for(const c of m.chunks){
  if(!Number.isInteger(c.bytes)||c.bytes<4||c.bytes%4||c.bytes>8*1024*1024||c.offset!==offset||
     offset+c.bytes>buffer.byteLength||filenames.has(c.file))throw new Error("Invalid weight chunk");
  filenames.add(c.file);
  const bytes=checked(dir,c.file,c.bytes,c.sha256);
  bytes.copy(destination,offset);offset+=c.bytes;
 }
 if(offset!==buffer.byteLength||sha(destination)!==m.binary_sha256)throw new Error("Full model checksum mismatch");
 // The binary hash pins all floats; manifest hash pins tensor names/order/offsets.
 if(!Number.isInteger(m.tokenizer.bytes)||m.tokenizer.bytes<1||m.tokenizer.bytes>100000)throw new Error("Tokenizer size invalid");
 const tok=new L.ByteBPE(JSON.parse(fatalText.decode(checked(dir,m.tokenizer.file,m.tokenizer.bytes,m.tokenizer.sha256))));
 const engine=new L.Engine(L.tensors(m,buffer),tok);
 return {engine,tok,revision:m.weights_sha256,source_run:m.source_run,buffer};
}
let runtime,active=null;
function tokensFor(tok,messages,limit){
 const question=messages[messages.length-1].content.trim();
 const current=[L.USER,...tok.encode(question),L.BOT];
 const budget=L.CONFIG.context-limit;
 if(current.length>Math.min(384,budget))return null;
 let prefix=[];
 // Oldest pairs can be dropped, never split a dialogue pair. Preserve case.
 for(let i=messages.length-3;i>=0;i-=2){
  const pair=[L.USER,...tok.encode(messages[i].content.trim()),L.BOT,...tok.encode(messages[i+1].content.trim()),L.END];
  if(pair.length+prefix.length+current.length>budget)break;
  prefix=pair.concat(prefix);
 }
 return prefix.concat(current);
}
async function generate(msg){
 if(active)return parentPort.postMessage({type:"result",id:msg.id,error:"busy"});
 let current={id:msg.id,cancelled:false};active=current;
 const {tok,engine}=runtime;
 try{
  const ids=tokensFor(tok,msg.messages,msg.limit);
  if(!ids)return parentPort.postMessage({type:"result",id:msg.id,error:"context"});
  const state=engine.state(),start=performance.now(),out=[];
  let logits,finish="length";
  const stopped=()=>current.cancelled||performance.now()-start>70000;
  for(let k=0;k<ids.length;k++){
   if(stopped())return parentPort.postMessage({type:"result",id:msg.id,error:current.cancelled?"cancelled":"timeout"});
   logits=engine.forward(ids[k],state);
   if(k%2===0)await pause();
  }
  // Actual model timings, measured in the inference worker. Tokenization,
  // queue/HTTP/cold boot are outside both; generation starts after prefill.
  const prefillMs=performance.now()-start;
  const generationStart=performance.now();
  for(let i=0;i<msg.limit;i++){
   if(stopped())return parentPort.postMessage({type:"result",id:msg.id,error:current.cancelled?"cancelled":"timeout"});
   const d=engine.distribution(logits);
   if(d.chosen===L.END){finish="stop";break;}
   out.push(d.chosen);
   await pause();
   if(i+1<msg.limit)logits=engine.forward(d.chosen,state);
  }
  const generationMs=performance.now()-generationStart;
  // Counts model IDs, not retokenized display text. END is not completion text;
  // original retained prompt includes USER/BOT/history END IDs.
  const usage={prompt_tokens:ids.length,completion_tokens:out.length,total_tokens:ids.length+out.length};
  const timings={generation_ms:generationMs,prefill_ms:prefillMs,
     tokens_per_second:generationMs>0?out.length*1000/generationMs:null};
  const bytes=tok.raw(out);
  let valid=true;try{fatalText.decode(bytes);}catch(e){valid=false;}
  if(!valid)return parentPort.postMessage({type:"result",id:msg.id,error:"invalid_utf8"});
  const content=tok.decode(out).trim();
  if(!content)return parentPort.postMessage({type:"result",id:msg.id,error:"empty"});
  return parentPort.postMessage({type:"result",id:msg.id,content,finish,usage,timings,elapsed_ms:Math.round(performance.now()-start)});
 }catch(e){return parentPort.postMessage({type:"result",id:msg.id,error:"inference"});}
 finally{active=null;}
}
try{
 runtime=load(workerData);
 parentPort.postMessage({type:"ready",revision:runtime.revision,source_run:runtime.source_run});
 parentPort.on("message",m=>{
  if(m.type==="generate")void generate(m);
  else if(m.type==="cancel"&&active&&active.id===m.id)active.cancelled=true;
 });
}catch(e){
 // No filesystem paths or prompt/token content in diagnostics.
 parentPort.postMessage({type:"fatal",reason:"MODEL_VERIFICATION_FAILED"});
 process.exitCode=1;parentPort.close();
}
