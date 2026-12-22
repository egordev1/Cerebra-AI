const {spawn}=require('child_process'),path=require('path'),assert=require('assert'),net=require('net'),http=require('http'),fs=require('fs');
const L=require('./live-engine.js');
const dir=path.resolve(process.argv[2]||path.join(__dirname,'../lumina-live-draft/live'));
const token='throwaway-local-smoke-'+('x'.repeat(32));
const hash='3aaec33fcc8c100009980b4515b2044c1426468e25db8f1e1d7b5d844320c7a7',weight='efc8838c876c380999a34ca2bfb74dbcd587029eb2cb3578578800c85440075c';
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
(async()=>{let child;
 try{
  const tmp=net.createServer();await new Promise(r=>tmp.listen(0,'127.0.0.1',r));const port=tmp.address().port;await new Promise(r=>tmp.close(r));
  child=spawn(process.execPath,[path.join(__dirname,'server.js')],{env:{...process.env,PORT:String(port),HOST:'127.0.0.1',
   LUMINA_API_TOKEN:token,LUMINA_MODEL_DIR:dir,LUMINA_MANIFEST_SHA256:hash,LUMINA_WEIGHTS_SHA256:weight},stdio:['ignore','pipe','pipe']});
  let logs='';child.stdout.on('data',d=>logs+=d);child.stderr.on('data',d=>logs+=d);
  const base='http://127.0.0.1:'+port,headers={'Content-Type':'application/json','Authorization':'Bearer '+token};
  let health,deadline=Date.now()+15000;
  while(Date.now()<deadline){try{health=await (await fetch(base+'/health')).json();if(health.status==='ready')break;}catch(e){}await sleep(75);}
  assert.equal(health?.status,'ready',logs);assert.equal(health.revision,weight);
  const body={model:'lumina',messages:[{role:'user',content:'Привет'}],max_tokens:32};
  async function post(data,h=headers){let r=await fetch(base+'/v1/chat',{method:'POST',headers:h,body:JSON.stringify(data)});return [r.status,await r.json(),r.headers.get('cache-control')];}
  assert.equal((await post(body,{'Content-Type':'application/json'}))[0],401);
  assert.equal((await post({...body,model:'other'}))[0],400);
  assert.equal((await post({...body,messages:[{role:'system',content:'no'}]}))[0],400);
  assert.equal((await post({...body,messages:[{role:'user',content:token}]}))[0],400);
  assert.equal((await post({...body,max_tokens:129}))[0],400);
  assert.equal((await post({...body,messages:[{role:'user',content:'а '.repeat(1000)}]}))[0],400);
  assert.equal((await post({...body,messages:[{role:'user',content:'а '.repeat(9000)}]}))[0],413);
  let t=performance.now(),[status,result,cache]=await post(body),elapsed=performance.now()-t;
  assert.equal(status,200,JSON.stringify(result));assert.equal(result.model,'lumina');assert.equal(result.revision,weight);
  assert.equal(result.choices[0].message.content,'Привет! О чём хочешь поговорить?');assert.equal(result.choices[0].finish_reason,'stop');assert.equal(cache,'no-store');
  const tok=new L.ByteBPE(JSON.parse(fs.readFileSync(path.join(dir,'tokenizer.json'))));
  const promptCount=2+tok.encode('Привет').length;
  function verifyTelemetry(reply,expectedPrompt,expectedCompletion){
    const u=reply.usage,m=reply.timings;
    assert(u&&m,JSON.stringify(reply));
    assert.equal(u.prompt_tokens,expectedPrompt);
    if(expectedCompletion!==undefined)assert.equal(u.completion_tokens,expectedCompletion);
    else assert(Number.isInteger(u.completion_tokens)&&u.completion_tokens>0);
    assert.equal(u.total_tokens,u.prompt_tokens+u.completion_tokens);
    assert(Number.isFinite(m.prefill_ms)&&m.prefill_ms>=0);
    assert(Number.isFinite(m.generation_ms)&&m.generation_ms>0);
    assert(Number.isFinite(m.tokens_per_second)&&m.tokens_per_second>0);
    assert(Math.abs(m.tokens_per_second-u.completion_tokens*1000/m.generation_ms)<1e-8);
  }
  // Verified Torch trace has 19 greedy steps including END -> 18 generated IDs.
  verifyTelemetry(result,promptCount,18);
  const oldUser='abcdefghijklmnopqrstuvwxyz0123456789 '.repeat(60);
  assert(3+tok.encode(oldUser.trim()).length+tok.encode('Ответ').length+promptCount>512-32);
  const dropped=await post({...body,messages:[{role:'user',content:oldUser},{role:'assistant',content:'Ответ'},{role:'user',content:'Привет'}]});
  assert.equal(dropped[0],200,JSON.stringify(dropped[1]));
  assert.equal(dropped[1].choices[0].message.content,result.choices[0].message.content);
  verifyTelemetry(dropped[1],promptCount,18);
  const kept=await post({...body,messages:[{role:'user',content:'Привет'},{role:'assistant',content:'Привет! О чём хочешь поговорить?'},{role:'user',content:'Привет'}]});
  assert.equal(kept[0],200,JSON.stringify(kept[1]));
  verifyTelemetry(kept[1],promptCount+3+tok.encode('Привет').length+tok.encode('Привет! О чём хочешь поговорить?').length);
  assert(!('usage' in (await post(body,{'Content-Type':'application/json'}))[1]));

  // Long request and concurrent second request; second must not get queued.
  let pending=post({model:'lumina',messages:[{role:'user',content:'Что изучает оптика?'}],max_tokens:128});
  let seen=false;for(let i=0;i<50;i++){if((await (await fetch(base+'/health')).json()).busy){seen=true;break;}await sleep(10);}
  assert(seen,'busy state not observed');
  assert.equal((await post(body))[0],429);let first=await pending;assert([200,422,504].includes(first[0]));
  assert(!logs.includes(token)&&!logs.includes('Привет'));
  console.log(JSON.stringify({tests:'actual V6 checkpoint, verified load, health, auth, wrong model, role, token, length, context, busy, no logging, real telemetry/EOS/retained/truncated prompt PASS',
                              answer:result.choices[0].message.content,elapsed_ms:Math.round(elapsed),revision:result.revision,usage:result.usage,timings:result.timings,retained_history_usage:kept[1].usage,dropped_history_usage:dropped[1].usage}));
 }catch(e){console.error(e);process.exitCode=1;}finally{if(child){child.kill('SIGTERM');await new Promise(r=>{let done=setTimeout(r,3000);child.on('exit',()=>{clearTimeout(done);r();});});}}
})();
