package dev.egor.cerebra;

import java.io.*;
import java.net.*;
import java.nio.charset.StandardCharsets;
import java.security.*;
import java.util.*;

final class Lumina {
 static final String URL_STRING="https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/dd26da440ef0330c47919d1ecae0966d24022222/qwen2.5-1.5b-instruct-q4_k_m.gguf";
 static final String SHA256="6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e";
 static final long SIZE=1117320736L;
 static final int CONTEXT=2048, MAX_TOKENS=192;
 static final boolean AVAILABLE;
 static {
  boolean loaded=false;
  try { System.loadLibrary("lumina");loaded=true; }
  catch(LinkageError|SecurityException ignored){}
  AVAILABLE=loaded;
 }
 static native long open(String path,int context,int threads);
 static native String reply(long handle,String prompt,int maxTokens);
 static native void close(long handle);

 static File model(File directory){return new File(directory,"lumina-qwen-6a1a2eb6.gguf");}
 static boolean ready(File f){return f.isFile()&&f.length()==SIZE;}
 interface Progress{void percent(int percent);}
 interface Cancel{boolean cancelled();}
 static void download(File target,Progress progress,Cancel cancel)throws Exception{
  if(ready(target))return;
  File parent=target.getParentFile();
  if(parent==null||parent.getUsableSpace()<SIZE+16*1024*1024)
   throw new IOException("Недостаточно места для Lumina");
  File part=File.createTempFile("lumina-", ".part",parent);
  HttpURLConnection conn=null;
  try{
   URL url=new URL(URL_STRING);
   for(int redirects=0;;redirects++){
    if(!"https".equals(url.getProtocol())||redirects>8)throw new IOException("Недопустимый адрес модели");
    conn=(HttpURLConnection)url.openConnection();
    conn.setConnectTimeout(15000);conn.setReadTimeout(30000);conn.setInstanceFollowRedirects(false);
    conn.setRequestProperty("Accept-Encoding","identity");
    conn.setRequestProperty("User-Agent","CerebraAI-Lumina");
    int code=conn.getResponseCode();
    if(code>=300&&code<400){String loc=conn.getHeaderField("Location");conn.disconnect();conn=null;if(loc==null)throw new IOException("Нет ссылки модели");url=new URL(url,loc);continue;}
    if(code!=200)throw new IOException("HTTP "+code);
    break;
   }
   long length=conn.getContentLengthLong();
   if(length>=0&&length!=SIZE)throw new IOException("Неожиданный размер модели");
   MessageDigest digest=MessageDigest.getInstance("SHA-256");
   long total=0;int last=-1;
   try(InputStream in=new BufferedInputStream(conn.getInputStream());FileOutputStream stream=new FileOutputStream(part)){
    byte[] b=new byte[128*1024];int n;
    while((n=in.read(b))!=-1){
     if(cancel.cancelled()||Thread.currentThread().isInterrupted())throw new InterruptedIOException("Загрузка отменена");
     total+=n;if(total>SIZE)throw new IOException("Превышен размер модели");
     digest.update(b,0,n);stream.write(b,0,n);
     int p=(int)(100*total/SIZE);if(p!=last){progress.percent(p);last=p;}
    }
    stream.getFD().sync();
   }
   StringBuilder actual=new StringBuilder();for(byte b:digest.digest())actual.append(String.format(Locale.ROOT,"%02x",b&255));
   if(total!=SIZE||!SHA256.equals(actual.toString()))throw new IOException("Контрольная сумма модели не совпала");
   if(cancel.cancelled()||Thread.currentThread().isInterrupted())throw new InterruptedIOException("Загрузка отменена");
   if(!part.renameTo(target))throw new IOException("Не удалось сохранить модель");
  }finally{if(conn!=null)conn.disconnect();if(part.exists())part.delete();}
 }
 // Untrusted chat text cannot inject literal ChatML role delimiters.
 static String safe(String text){return text.replace("<|","< |").replace("|>","| >").replace("\u0000"," ");}
 static int size(String s){return s.getBytes(StandardCharsets.UTF_8).length;}
 static String turn(String role,String text){return "<|im_start|>"+role+"\n"+safe(text)+"<|im_end|>\n";}
 static String prompt(String query,List<String[]> previous){
  String system=turn("system","Ты Lumina, разговорная модель приложения Cerebra AI. Отвечай на русском языке, полезно, ясно и честно. Учитывай предыдущие сообщения. Если не знаешь ответ, скажи об этом.");
  String current=turn("user",query)+"<|im_start|>assistant\n";
  final int maxBytes=1700;
  if(size(system+current)>maxBytes)throw new IllegalArgumentException("Для Lumina сократи вопрос");
  String context="";
  for(int i=previous.size()-1;i>=Math.max(0,previous.size()-3);i--){
   String[] p=previous.get(i);
   if(p==null||p.length<2)continue;
   String pair=turn("user",p[0])+turn("assistant",p[1]);
   if(size(system+pair+context+current)>maxBytes)break;
   context=pair+context;
  }
  return system+context+current;
 }
}
