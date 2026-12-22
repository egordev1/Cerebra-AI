package dev.egor.cerebra;
import java.io.*;
import java.net.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import javax.net.ssl.HttpsURLConnection;
import org.json.*;

/** Direct HTTPS client for a user-configured own Lumina service. No third-party AI API. */
public final class OwnLumina {
 private static final String PATH="/v1/chat";
 public static final int MAX_TOKENS=128;
 private static final int MAX_QUERY_BYTES=510,MAX_HISTORY_BYTES=512,MAX_RESPONSE_BYTES=128*1024;
 private OwnLumina(){}
 public static final class Failure extends IOException{Failure(String message){super(message);}}
 static String normalizeEndpoint(String value){
  if(value==null||value.length()>150)return null;
  try{
   URI uri=new URI(value.trim());
   String host=uri.getHost(),path=uri.getRawPath();
   if(!"https".equalsIgnoreCase(uri.getScheme())||host==null||uri.getRawUserInfo()!=null||
      uri.getPort()!=-1||uri.getRawQuery()!=null||uri.getRawFragment()!=null)return null;
   host=host.toLowerCase(Locale.ROOT);
   if(!host.matches("[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\\.onrender\\.com"))return null;
   if(path!=null&&!path.isEmpty()&&!path.equals("/")&&!path.equals(PATH))return null;
   return "https://"+host;
  }catch(URISyntaxException ignored){return null;}
 }
 static boolean validEndpoint(String value){return normalizeEndpoint(value)!=null;}
 static boolean validToken(String value){return value!=null&&value.matches("[A-Za-z0-9_.-]{20,512}");}
 static int bytes(String s){return s.getBytes(StandardCharsets.UTF_8).length;}
 static String redact(String s,String secret){return secret==null||secret.isEmpty()?s:s.replace(secret,"[скрыто]");}
 static JSONObject message(String role,String content)throws JSONException{return new JSONObject().put("role",role).put("content",content);}
 static JSONObject payload(String token,String query,List<String[]> previous)throws IOException{
  if(!validToken(token))throw new Failure("Проверь ключ подключения в настройках.");
  if(query==null||query.trim().isEmpty())throw new Failure("Введите сообщение.");
  if(query.contains(token))throw new Failure("Не отправляй ключ доступа в чат. Храни его только в настройках.");
  if(bytes(query.trim().toLowerCase(Locale.ROOT))>MAX_QUERY_BYTES)throw new Failure("Сообщение слишком длинное для экспериментальной модели.");
  try{
   JSONArray messages=new JSONArray();
   List<String[]> recent=new ArrayList<>();int remain=MAX_HISTORY_BYTES;
   for(int i=previous==null?-1:previous.size()-1;i>=0&&recent.size()<3;i--){
    String[] p=previous.get(i);
    if(p==null||p.length<2||p[0]==null||p[1]==null)continue;
    String q=redact(p[0],token),a=redact(p[1],token);int cost=bytes(q)+bytes(a);
    if(cost>remain)break;
    recent.add(0,new String[]{q,a});remain-=cost;
   }
   for(String[] p:recent){messages.put(message("user",p[0]));messages.put(message("assistant",p[1]));}
   messages.put(message("user",query));
   return new JSONObject().put("model","lumina").put("messages",messages).put("max_tokens",MAX_TOKENS);
  }catch(JSONException ignored){throw new Failure("Не удалось подготовить сообщение.");}
 }
 static String read(InputStream src)throws IOException{
  if(src==null)return "";
  try(InputStream in=src;ByteArrayOutputStream out=new ByteArrayOutputStream()){
   byte[] buffer=new byte[4096];int n;
   while((n=in.read(buffer))!=-1){if(out.size()+n>MAX_RESPONSE_BYTES)throw new Failure("Сервер прислал слишком большой ответ.");out.write(buffer,0,n);}
   return new String(out.toByteArray(),StandardCharsets.UTF_8);
  }
 }
 static Failure statusError(int code){
  if(code==401||code==403)return new Failure("Сервер отклонил ключ. Проверь настройки Lumina.");
  if(code==404)return new Failure("Сервер Lumina не найден. Проверь адрес подключения.");
  if(code==429)return new Failure("Слишком много запросов. Попробуй позже.");
  if(code>=300&&code<400)return new Failure("Перенаправление заблокировано для защиты ключа.");
  if(code==400||code==413||code==422)return new Failure("Сервер не принял сообщение. Попробуй более короткий вопрос.");
  if(code>=500)return new Failure("Сервер Lumina временно недоступен. Возможно, он запускается после паузы.");
  return new Failure("Сервер отклонил запрос (HTTP "+code+").");
 }
 static String parse(String raw,int status,String token)throws IOException{
  if(status<200||status>=300)throw statusError(status);
  try{
   JSONObject data=new JSONObject(raw);
   if(!"lumina".equals(data.optString("model")))throw new Failure("Сервер использует неизвестную модель.");
   String revision=data.optString("revision");
   if(!revision.matches("[0-9a-fA-F]{64}"))throw new Failure("Не удалось определить версию собственной модели.");
   JSONObject choice=data.getJSONArray("choices").getJSONObject(0);
   String finish=choice.optString("finish_reason");
   if("timeout".equals(finish))throw new Failure("Модель не успела ответить. Попробуй короткий вопрос.");
   if(!"stop".equals(finish)&&!"length".equals(finish))throw new Failure("Сервер не подтвердил завершение генерации.");
   JSONObject msg=choice.getJSONObject("message");
   if(!"assistant".equals(msg.optString("role")))throw new Failure("Сервер вернул неизвестную роль.");
   Object answer=msg.opt("content");
   if(!(answer instanceof String)||((String)answer).trim().isEmpty())throw new Failure("Сервер не вернул ответ.");
   return redact(((String)answer).trim(),token);
  }catch(JSONException ignored){throw new Failure("Сервер вернул неизвестный формат ответа.");}
 }
 public static String reply(String endpoint,String token,String query,List<String[]> previous)throws IOException{
  String base=normalizeEndpoint(endpoint);if(base==null||!validToken(token))throw new Failure("Проверь адрес сервера и ключ подключения.");
  byte[] body=payload(token,query,previous).toString().getBytes(StandardCharsets.UTF_8);
  HttpsURLConnection c=null;
  try{
   c=(HttpsURLConnection)new URL(base+PATH).openConnection();
   c.setInstanceFollowRedirects(false);c.setUseCaches(false);c.setRequestMethod("POST");
   c.setConnectTimeout(15000);c.setReadTimeout(150000);c.setDoOutput(true);
   c.setRequestProperty("Authorization","Bearer "+token);
   c.setRequestProperty("Content-Type","application/json; charset=utf-8");c.setRequestProperty("Accept","application/json");
   c.setFixedLengthStreamingMode(body.length);
   try(OutputStream out=c.getOutputStream()){out.write(body);}
   int status=c.getResponseCode();
   if(status<200||status>=300)throw statusError(status);
   return parse(read(c.getInputStream()),status,token);
  }catch(Failure e){throw e;}
   catch(SocketTimeoutException ignored){throw new Failure("Сервер долго отвечает. Попробуй позже.");}
   catch(IOException|RuntimeException ignored){throw new Failure("Не удалось связаться с сервером Lumina. Проверь интернет и адрес.");}
  finally{if(c!=null)c.disconnect();}
 }
}
