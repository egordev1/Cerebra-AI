/* Render-ready original Lumina 10M CPU API, no external inference. */
"use strict";
const http=require("http"),path=require("path"),crypto=require("crypto"),{Worker}=require("worker_threads");
const SECRET=process.env.LUMINA_API_TOKEN||"";
const MANIFEST_HASH=process.env.LUMINA_MANIFEST_SHA256||"",WEIGHT_HASH=process.env.LUMINA_WEIGHTS_SHA256||"";
const MODEL_DIR=path.resolve(process.env.LUMINA_MODEL_DIR||path.join(__dirname,"live"));
const PORT=Number(process.env.PORT||10000), HOST=process.env.HOST||"0.0.0.0";
if(SECRET.length<32||SECRET.length>256||!/^[!-~]+$/.test(SECRET)||
 !/^[a-f0-9]{64}$/.test(MANIFEST_HASH)||!/^[a-f0-9]{64}$/.test(WEIGHT_HASH)||
 !Number.isInteger(PORT)||PORT<1||PORT>65535){
 console.error("Set LUMINA_API_TOKEN and both pinned SHA256 environment variables; no server started.");process.exit(1);
}
const secret=Buffer.from(SECRET,"ascii");
let worker=null,ready=false,revision=null,sourceRun=null,active=null,next=1,stopping=false,failures=0;
function send(res,status,value){
 if(res.destroyed||res.writableEnded)return;
 const body=JSON.stringify(value);
 res.writeHead(status,{"Content-Type":"application/json; charset=utf-8","Cache-Control":"no-store","X-Content-Type-Options":"nosniff","Content-Length":Buffer.byteLength(body)});
 res.end(body);
}
const error=(res,status,code,message)=>send(res,status,{error:{code,message}});
function finishActive(){
 const a=active;if(!a)return null;
 active=null;clearTimeout(a.timer);a.res.off("close",a.close);return a;
}
function modelError(res,name){
 switch(name){
  case "context":return error(res,400,"context_limit","Вопрос слишком длинный для контекста Lumina.");
  case "timeout":return error(res,504,"timeout","Модель не успела ответить. Попробуйте короткий вопрос.");
  case "cancelled":return error(res,503,"cancelled","Запрос прерван.");
  case "invalid_utf8":return error(res,422,"invalid_text","Модель сформировала некорректный текст.");
  case "empty":return error(res,422,"empty_reply","Модель не сформировала ответ.");
  case "busy":return error(res,429,"busy","Модель занята. Попробуйте позже.");
  default:return error(res,500,"inference","Ошибка вычисления Lumina.");
 }
}
function realTelemetry(usage,timings){
 if(!usage||!timings)return false;
 const {prompt_tokens:p,completion_tokens:c,total_tokens:t}=usage;
 const {generation_ms:g,prefill_ms:f,tokens_per_second:s}=timings;
 if(!Number.isInteger(p)||p<2||p>512||!Number.isInteger(c)||c<1||c>128||
    !Number.isInteger(t)||t!==p+c||t>512)return false;
 if(![g,f,s].every(Number.isFinite)||g<=0||f<0||s<0)return false;
 return Math.abs(s-c*1000/g)<=Math.max(1e-8,Math.abs(s)*1e-8);
}
function startWorker(){
 if(stopping)return;
 ready=false;revision=null;sourceRun=null;
 const w=new Worker(path.join(__dirname,"model-worker.js"),{workerData:{dir:MODEL_DIR,manifestHash:MANIFEST_HASH,weightsHash:WEIGHT_HASH}});
 worker=w;
 w.on("message",m=>{
  if(worker!==w)return;
  if(m.type==="ready"){ready=true;revision=m.revision;sourceRun=m.source_run;failures=0;console.log("Lumina model verified and ready.");}
  else if(m.type==="fatal"){ready=false;console.error("Lumina model verification failed; no inference possible.");}
  else if(m.type==="result"&&active&&active.id===m.id){
   const a=finishActive();if(!a)return;
   if(m.error)return modelError(a.res,m.error);
   // Defense in depth: never disclose credential even if model somehow emitted it.
   const content=String(m.content||"").split(SECRET).join("[скрыто]");
   if(!content)return modelError(a.res,"empty");
   const reply={model:"lumina",revision,choices:[{index:0,message:{role:"assistant",content},finish_reason:m.finish}]};
   // Additional optional fields preserve existing Android/Windows API behavior.
   // Missing/invalid timings never become a fabricated speed estimate.
   if(realTelemetry(m.usage,m.timings)){reply.usage=m.usage;reply.timings=m.timings;}
   send(a.res,200,reply);
  }
 });
 w.on("error",()=>{if(worker===w)console.error("Lumina worker failure.");});
 w.on("exit",()=>{if(worker!==w)return;worker=null;ready=false;
  const a=finishActive();if(a)error(a.res,503,"worker_stopped","Сервис временно недоступен.");
  if(!stopping&&failures++<2)setTimeout(startWorker,3000);
 });
}
function auth(req){
 const h=req.headers.authorization;
 if(typeof h!=="string"||!h.startsWith("Bearer "))return false;
 const supplied=Buffer.from(h.slice(7),"utf8");
 return supplied.length===secret.length&&crypto.timingSafeEqual(supplied,secret);
}
function input(req,res){
 return new Promise(resolve=>{
  let buffers=[],total=0,done=false;
  const fail=(status,code,message)=>{if(done)return;done=true;error(res,status,code,message);req.resume();resolve(null);};
  const len=Number(req.headers["content-length"]||0);
  if(!Number.isSafeInteger(len)||len<0||len>16*1024)return fail(413,"request_too_large","Текст запроса слишком длинный.");
  if(!/^application\/json(?:\s*;|$)/i.test(req.headers["content-type"]||""))return fail(415,"bad_content_type","Нужен JSON.");
  req.on("data",chunk=>{
   if(done)return;total+=chunk.length;
   if(total>16*1024)return fail(413,"request_too_large","Текст запроса слишком длинный.");
   buffers.push(chunk);
  });
  req.on("end",()=>{
   if(done)return;done=true;
   try{resolve(JSON.parse(new TextDecoder("utf-8",{fatal:true,ignoreBOM:true}).decode(Buffer.concat(buffers))));}
   catch(e){error(res,400,"bad_json","Некорректный JSON.");resolve(null);}
  });
  req.on("error",()=>{if(!done){done=true;resolve(null);}});
  req.on("aborted",()=>{if(!done){done=true;resolve(null);}});
 });
}
const server=http.createServer(async(req,res)=>{
 try{
  const url=new URL(req.url,"http://localhost");
  if(req.method==="GET"&&url.pathname==="/health"){
   return send(res,ready?200:503,{status:ready?"ready":"loading",model:"lumina",revision:ready?revision:null,busy:!!active});
  }
  if(req.method!=="POST"||!["/v1/chat","/v1/chat/completions"].includes(url.pathname)){
   req.resume();return error(res,404,"not_found","Метод не найден.");
  }
  if(!auth(req)){req.resume();return error(res,401,"unauthorized","Неверный API-токен.");}
  if(!ready||!worker){req.resume();return error(res,503,"not_ready","Модель загружается. Попробуйте позже.");}
  if(active){req.resume();return error(res,429,"busy","Модель занята. Попробуйте позже.");}
  let body=await input(req,res);if(body===null||res.destroyed||res.writableEnded)return;
  // A second request may have become active during body reading.
  if(active)return error(res,429,"busy","Модель занята. Попробуйте позже.");
  if(!ready||!worker)return error(res,503,"not_ready","Модель загружается. Попробуйте позже.");
  if(!body||typeof body!=="object"||Array.isArray(body)||(body.model!==undefined&&body.model!=="lumina"))
   return error(res,400,"bad_request","Нужна модель lumina.");
  const messages=body.messages,limit=body.max_tokens===undefined?128:body.max_tokens;
  if(!Number.isInteger(limit)||limit<1||limit>128)return error(res,400,"bad_request","max_tokens должен быть от 1 до 128.");
  if(!Array.isArray(messages)||messages.length<1||messages.length>7||messages.length%2!==1)
   return error(res,400,"bad_request","Нужно до трёх пар диалога и новый вопрос.");
  let good=[];
  for(let i=0;i<messages.length;i++){
   const m=messages[i],role=i%2?"assistant":"user";
   if(!m||typeof m!=="object"||m.role!==role||typeof m.content!=="string"||!m.content.trim()||
      Buffer.byteLength(m.content,"utf8")>4096||m.content.includes(SECRET)||
      (typeof m.content.isWellFormed==="function"&&!m.content.isWellFormed()))
    return error(res,400,"bad_request","Недопустимый текст или роль; не передавайте токен в диалог.");
   good.push({role,content:m.content});
  }
  const id=next++;
  const close=()=>{if(active&&active.id===id&&worker)worker.postMessage({type:"cancel",id});};
  // Kill a stuck worker after grace period and reload pinned weights. Never retry a user message.
  const timer=setTimeout(()=>{
   if(!active||active.id!==id)return;
   const a=finishActive();if(a)modelError(a.res,"timeout");ready=false;
   if(worker)void worker.terminate();
  },85000);
  active={id,res,timer,close};res.on("close",close);
  worker.postMessage({type:"generate",id,messages:good,limit});
 }catch(e){req.resume();error(res,500,"internal_error","Ошибка сервера.");}
});
server.headersTimeout=15000;
server.requestTimeout=25000;
server.keepAliveTimeout=5000;
server.on("clientError",(_e,socket)=>{if(socket.writable)socket.end("HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n");});
server.listen(PORT,HOST,()=>{console.log("Lumina HTTP service started; waiting for model verification.");startWorker();});
function shutdown(){
 if(stopping)return;stopping=true;ready=false;
 const a=finishActive();if(a)error(a.res,503,"shutdown","Сервис перезапускается.");
 if(worker)void worker.terminate();
 server.close(()=>process.exit(0));setTimeout(()=>process.exit(0),10000).unref();
}
process.on("SIGTERM",shutdown);process.on("SIGINT",shutdown);
