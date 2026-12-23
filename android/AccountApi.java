package dev.egor.cerebra;
import org.json.*;
import java.net.*;
import java.io.*;
import java.nio.charset.StandardCharsets;
import javax.net.ssl.HttpsURLConnection;

/** Separate account service; never forwards account tokens to a model-only endpoint. */
final class AccountApi {
 interface Transport { JSONObject call(String base,String method,String path,String token,JSONObject body)throws Exception; }
 static final class Error extends IOException { final int status; Error(int s,String m){super(m);status=s;} }
 static String base(String raw){return OwnLumina.normalizeEndpoint(raw);}
 static JSONObject credentials(String u,String p)throws JSONException{return new JSONObject().put("username",u).put("password",p);}
 final String endpoint; final Transport transport;
 AccountApi(String endpoint){this(endpoint,AccountApi::network);}
 AccountApi(String endpoint,Transport t){this.endpoint=base(endpoint);if(this.endpoint==null)throw new IllegalArgumentException("Invalid endpoint");transport=t;}
 JSONObject call(String method,String path,String token,JSONObject body)throws Exception{return transport.call(endpoint,method,path,token,body);}
 void register(String u,String p)throws Exception{call("POST","/auth/register",null,credentials(u,p));}
 JSONObject login(String u,String p)throws Exception{
  JSONObject a=call("POST","/auth/login",null,credentials(u,p));
  if(!"Bearer".equals(a.optString("token_type"))||!OwnLumina.validToken(a.optString("token"))||a.optString("token_id").isEmpty()||!a.has("expires_at"))throw new Error(502,"Сервер не подтвердил сессию.");
  return a;
 }
 JSONObject me(String t)throws Exception{
  JSONObject a=call("GET","/auth/me",t,null);String role=a.optString("role");
  if(a.optString("username").isEmpty()||!(role.equals("user")||role.equals("admin")||role.equals("owner")))throw new Error(502,"Неизвестный формат аккаунта.");
  return a;
 }
 JSONObject limits(String t)throws Exception{return validateLimits(call("GET","/auth/limits",t,null));}
 JSONObject selfLimit(String t,boolean u)throws Exception{return validateLimits(call("POST","/owner/limits/self",t,new JSONObject().put("unlimited",u)));}
 void setLimit(String t,String u,int limit)throws Exception{if(limit<1||limit>600)throw new Error(400,"Лимит от 1 до 600.");call("POST","/admin/accounts/limits",t,new JSONObject().put("username",u).put("limit",limit));}
 void block(String t,String u)throws Exception{call("POST","/admin/accounts/block",t,new JSONObject().put("username",u));}
 void revoke(String t,String id)throws Exception{call("POST","/auth/tokens/revoke",t,new JSONObject().put("token_id",id));}
 static JSONObject validateLimits(JSONObject r)throws Exception{
  if(!(r.opt("unlimited") instanceof Boolean)||r.optInt("window_seconds",0)<1||r.optInt("used",-1)<0||(!r.optBoolean("unlimited")&&(r.optInt("limit",-1)<1||r.optInt("remaining",-1)<0)))throw new Error(502,"Неизвестный формат лимитов.");return r;
 }
 static String friendly(int c){switch(c){case 400:return "Проверь данные запроса.";case 401:return "Сессия истекла или аккаунт заблокирован.";case 403:return "Доступ запрещён сервером.";case 409:return "Такой аккаунт уже существует.";case 429:return "Лимит запросов исчерпан.";default:return "Сервер отклонил запрос (HTTP "+c+").";}}
 static JSONObject network(String base,String method,String path,String token,JSONObject body)throws Exception{
  HttpsURLConnection c=(HttpsURLConnection)new URL(base+path).openConnection();
  try{
   c.setRequestMethod(method);c.setInstanceFollowRedirects(false);c.setUseCaches(false);c.setConnectTimeout(15000);c.setReadTimeout(30000);c.setRequestProperty("Accept","application/json");
   if(token!=null){if(!OwnLumina.validToken(token))throw new Error(401,friendly(401));c.setRequestProperty("Authorization","Bearer "+token);}
   if(body!=null){byte[] b=body.toString().getBytes(StandardCharsets.UTF_8);c.setRequestProperty("Content-Type","application/json");c.setDoOutput(true);c.setFixedLengthStreamingMode(b.length);try(OutputStream out=c.getOutputStream()){out.write(b);}}
   int code=c.getResponseCode();if(code<200||code>=300)throw new Error(code,friendly(code));return new JSONObject(OwnLumina.read(c.getInputStream()));
  }finally{c.disconnect();}
 }
}
