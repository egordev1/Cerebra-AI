/* Own Lumina 10M float32 CPU inference, browser/worker/Node. No network here. */
(function(root){
"use strict";
const CONFIG={width:320,layers:7,heads:10,context:512,vocab:2048};
const PAD=256,USER=257,BOT=258,END=259,START=260;
const TE=new TextEncoder(), TD=new TextDecoder("utf-8",{fatal:false,ignoreBOM:true});
const SPECIAL={256:"<PAD>",257:"<USER>",258:"<BOT>",259:"<END>"};
function hex(bytes){let s="";for(const b of bytes)s+=b.toString(16).padStart(2,"0");return s;}
function concat(list){let n=0;for(const a of list)n+=a.length;const out=new Uint8Array(n);let p=0;for(const a of list){out.set(a,p);p+=a.length;}return out;}
function rankKey(a,b){return a*CONFIG.vocab+b;}
class ByteBPE{
 constructor(doc){
  if(doc.format!=="lumina-byte-bpe-v1"||!Array.isArray(doc.merges)||doc.merges.length+START!==CONFIG.vocab||
    !doc.specials||doc.specials.pad!==PAD||doc.specials.user!==USER||doc.specials.bot!==BOT||doc.specials.end!==END)throw Error("Некорректный токенизатор");
  this.merges=doc.merges;this.ranks=new Map();this.bytes=Array.from({length:256},(_,i)=>new Uint8Array([i]));
  for(let i=0;i<doc.merges.length;i++){
   const pair=doc.merges[i],id=START+i;
   if(!Array.isArray(pair)||pair.length!==2||!pair.every(x=>Number.isInteger(x)&&x>=0&&x<id&&this.bytes[x]))throw Error("Повреждён словарь");
   let key=rankKey(pair[0],pair[1]);if(this.ranks.has(key))throw Error("Повтор BPE");
   this.ranks.set(key,i);this.bytes[id]=concat(pair.map(x=>this.bytes[x]));
   if(this.bytes[id].length>128)throw Error("Слишком длинный BPE");
  }
 }
 encode(text){
  if(typeof text!=="string")throw Error("Некорректный текст");
  const out=[];
  // Mirrors Python Unicode \s+ | \w+ | [^\w\s]+ including ASCII controls in \s.
  const parts=text.match(/[\p{White_Space}\x1c-\x1f]+|[\p{L}\p{N}_]+|[^\p{White_Space}\x1c-\x1f\p{L}\p{N}_]+/gu)||[];
  for(const part of parts){
   const b=TE.encode(part);
   for(let p=0;p<b.length;p+=128){
    let ids=Array.from(b.subarray(p,p+128));
    for(;;){
     let best=Infinity,a=-1,z=-1;
     for(let j=0;j+1<ids.length;j++){
      const rank=this.ranks.get(rankKey(ids[j],ids[j+1]));
      if(rank!==undefined&&rank<best){best=rank;a=ids[j];z=ids[j+1];}
     }
     if(!Number.isFinite(best))break;
     const next=[];
     for(let j=0;j<ids.length;){if(ids[j]===a&&ids[j+1]===z){next.push(START+best);j+=2;}else next.push(ids[j++]);}
     ids=next;
    }
    out.push(...ids);
   }
  }
  return out;
 }
 tokenInfo(id){
  if(id in SPECIAL)return {id,display:SPECIAL[id],bytes_hex:null,utf8_fragment:false,special:true};
  let b=this.bytes[id];if(!b)throw Error("Неизвестный токен");
  let display,fragment=false;
  try {display=new TextDecoder("utf-8",{fatal:true,ignoreBOM:true}).decode(b).replace(/ /g,"␠").replace(/\n/g,"↵").replace(/\t/g,"⇥").replace(/\r/g,"␍");}
  catch(e){display="["+Array.from(b,x=>x.toString(16).padStart(2,"0")).join(" ")+"]";fragment=true;}
  return {id,display,bytes_hex:hex(b),utf8_fragment:fragment,special:false};
 }
 raw(ids){return concat(ids.filter(id=>!(id in SPECIAL)).map(id=>this.bytes[id]));}
 decode(ids){return TD.decode(this.raw(ids));}
}
function shapes(){
 const d=CONFIG.width,l=CONFIG.layers;
 const out={"embed.weight":[CONFIG.vocab,d],"pos.weight":[CONFIG.context,d],"head.weight":[CONFIG.vocab,d]};
 for(let i=0;i<l;i++){
  const p="blocks."+i+".";
  for(const [k,v] of Object.entries({"norm.weight":[d],"norm.bias":[d],"qkv.weight":[3*d,d],"qkv.bias":[3*d],"proj.weight":[d,d],"proj.bias":[d],"ff.0.weight":[d],"ff.0.bias":[d],"ff.1.weight":[4*d,d],"ff.1.bias":[4*d],"ff.3.weight":[d,4*d],"ff.3.bias":[d]}))out[p+k]=v;
 }
 out["blocks."+l+".weight"]=[d];out["blocks."+l+".bias"]=[d];return out;
}
const count=s=>s.reduce((a,b)=>a*b,1);
function configOK(c){return c&&Object.keys(CONFIG).every(k=>c[k]===CONFIG[k]);}
function tensors(manifest,buffer){
 if(!configOK(manifest.config)||manifest.format!=="lumina10m-live-f32-v1"||manifest.dtype!=="float32-le")throw Error("Модель другой архитектуры");
 if(!(buffer instanceof ArrayBuffer)||buffer.byteLength!==10105920*4)throw Error("Неверный размер модели");
 const e=shapes(),m=manifest.tensors;
 if(!m||Object.keys(m).length!==Object.keys(e).length)throw Error("Неполная модель");
 const ranges=[],out={};
 for(const [name,shape] of Object.entries(e)){
  const s=m[name],n=count(shape);
  if(!s||!Array.isArray(s.shape)||s.shape.length!==shape.length||s.shape.some((x,i)=>x!==shape[i])||
   !Number.isInteger(s.byte_offset)||s.byte_offset<0||s.byte_offset%4||s.byte_length!==n*4||s.byte_offset+s.byte_length>buffer.byteLength)throw Error("Некорректный тензор");
  ranges.push([s.byte_offset,s.byte_offset+s.byte_length]);
  out[name]=new Float32Array(buffer,s.byte_offset,n);
  for(const v of out[name])if(!Number.isFinite(v))throw Error("Модель содержит некорректные числа");
 }
 ranges.sort((a,b)=>a[0]-b[0]);let pos=0;for(const r of ranges){if(r[0]!==pos)throw Error("Пересечение тензоров");pos=r[1];}
 if(pos!==buffer.byteLength)throw Error("Лишние данные модели");
 return out;
}
function layernorm(x,w,b,out){
 let mu=0;for(const v of x)mu+=v;mu/=x.length;
 let variance=0;for(const v of x){let q=v-mu;variance+=q*q;}variance/=x.length;
 const scale=1/Math.sqrt(variance+1e-5);for(let i=0;i<x.length;i++)out[i]=(x[i]-mu)*scale*w[i]+b[i];
}
function linear(x,w,b,out){
 const d=x.length, n=out.length;
 for(let row=0;row<n;row++){
  let index=row*d,s0=0,s1=0,s2=0,s3=0;
  let col=0;for(;col+3<d;col+=4){s0+=x[col]*w[index+col];s1+=x[col+1]*w[index+col+1];s2+=x[col+2]*w[index+col+2];s3+=x[col+3]*w[index+col+3];}
  let sum=(s0+s1)+(s2+s3);for(;col<d;col++)sum+=x[col]*w[index+col];
  out[row]=sum+(b?b[row]:0);
 }
}
// Abramowitz-Stegun erf approximation (absolute error below 1.5e-7).
function gelu(x){
 const z=x*0.7071067811865475,a=Math.abs(z),t=1/(1+0.3275911*a);
 const erf=Math.sign(z)*(1-(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t*Math.exp(-a*a));
 return 0.5*x*(1+erf);
}
class Engine{
 constructor(weights,tokenizer){
  this.w=weights;this.tok=tokenizer;
  if(new Uint8Array(new Uint16Array([1]).buffer)[0]!==1)throw Error("Требуется little-endian устройство");
  const d=CONFIG.width;
  this.norm=new Float32Array(d);this.qkv=new Float32Array(d*3);this.attn=new Float32Array(d);
  this.res=new Float32Array(d);this.ff=new Float32Array(d*4);this.logits=new Float32Array(CONFIG.vocab);
 }
 state(){
  return {pos:0,k:Array.from({length:CONFIG.layers},()=>new Float32Array(CONFIG.context*CONFIG.width)),
             v:Array.from({length:CONFIG.layers},()=>new Float32Array(CONFIG.context*CONFIG.width))};
 }
 forward(token,state){
  const w=this.w,d=CONFIG.width,heads=CONFIG.heads,hd=d/heads,p=state.pos;
  if(p>=CONFIG.context||!Number.isInteger(token)||token<0||token>=CONFIG.vocab)throw Error("Контекст или токен вне диапазона");
  const x=new Float32Array(d),norm=this.norm,qkv=this.qkv,attn=this.attn,res=this.res,ff=this.ff;
  for(let i=0;i<d;i++)x[i]=w["embed.weight"][token*d+i]+w["pos.weight"][p*d+i];
  const score=new Float32Array(p+1),scale=1/Math.sqrt(hd);
  for(let l=0;l<CONFIG.layers;l++){
   const key="blocks."+l+".";
   layernorm(x,w[key+"norm.weight"],w[key+"norm.bias"],norm);
   linear(norm,w[key+"qkv.weight"],w[key+"qkv.bias"],qkv);
   const K=state.k[l],V=state.v[l];K.set(qkv.subarray(d,d*2),p*d);V.set(qkv.subarray(d*2),p*d);
   for(let h=0;h<heads;h++){
    const off=h*hd;let maximum=-Infinity;
    for(let j=0;j<=p;j++){
     let s=0;const at=j*d+off;for(let i=0;i<hd;i++)s+=qkv[off+i]*K[at+i];
     score[j]=s*scale;maximum=Math.max(maximum,score[j]);
    }
    let denom=0;for(let j=0;j<=p;j++){score[j]=Math.exp(score[j]-maximum);denom+=score[j];}
    for(let i=0;i<hd;i++){let s=0;for(let j=0;j<=p;j++)s+=score[j]*V[j*d+off+i];attn[off+i]=s/denom;}
   }
   linear(attn,w[key+"proj.weight"],w[key+"proj.bias"],res);
   for(let i=0;i<d;i++)x[i]+=res[i];
   layernorm(x,w[key+"ff.0.weight"],w[key+"ff.0.bias"],norm);
   linear(norm,w[key+"ff.1.weight"],w[key+"ff.1.bias"],ff);
   for(let i=0;i<ff.length;i++)ff[i]=gelu(ff[i]);
   linear(ff,w[key+"ff.3.weight"],w[key+"ff.3.bias"],res);
   for(let i=0;i<d;i++)x[i]+=res[i];
  }
  layernorm(x,w["blocks."+CONFIG.layers+".weight"],w["blocks."+CONFIG.layers+".bias"],norm);
  linear(norm,w["head.weight"],null,this.logits);
  state.pos++;return this.logits;
 }
 distribution(logits){
  let best=-1,maximum=-Infinity;
  for(let i=0;i<CONFIG.vocab;i++){if(i>=PAD&&i<END)continue;const v=logits[i];if(!Number.isFinite(v))throw Error("Некорректные логиты");if(v>maximum){maximum=v;best=i;}}
  const p=new Float64Array(CONFIG.vocab),top=[];
  let sum=0;for(let i=0;i<p.length;i++){if(i>=PAD&&i<END)continue;p[i]=Math.exp(logits[i]-maximum);sum+=p[i];}
  if(!Number.isFinite(sum)||sum<=0)throw Error("Некорректное распределение");
  for(let i=0;i<p.length;i++){if(i>=PAD&&i<END)continue;p[i]/=sum;top.push(i);}
  top.sort((a,b)=>p[b]-p[a]||a-b);
  return {chosen:best,selected:{...this.tok.tokenInfo(best),probability:p[best]},top5:top.slice(0,5).map(i=>({...this.tok.tokenInfo(i),probability:p[i]})),
          other_probability:Math.max(0,1-top.slice(0,5).reduce((a,i)=>a+p[i],0))};
 }
}
const api={CONFIG,PAD,USER,BOT,END,ByteBPE,Engine,tensors,shapes,hex,configOK};
if(typeof module!=="undefined"&&module.exports)module.exports=api;
else root.LuminaLive=api;
})(typeof globalThis!=="undefined"?globalThis:this);
