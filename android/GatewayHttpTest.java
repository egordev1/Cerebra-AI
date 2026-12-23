package dev.egor.cerebra;
import org.json.*;import java.net.*;import java.io.*;import java.nio.charset.StandardCharsets;
public final class GatewayHttpTest {
 static int n;
 static void ok(boolean b){if(!b)throw new AssertionError("case "+n);n++;}
 static JSONObject http(String base,String method,String path,String token,JSONObject body)throws Exception{
  // Test-only loopback transport. It is not compiled into the APK.
  HttpURLConnection c=(HttpURLConnection)new URL(base+path).openConnection();
  try{c.setInstanceFollowRedirects(false);c.setRequestMethod(method);c.setConnectTimeout(2000);c.setReadTimeout(5000);
   if(token!=null)c.setRequestProperty("Authorization","Bearer "+token);
   if(body!=null){byte[] b=body.toString().getBytes(StandardCharsets.UTF_8);c.setRequestProperty("Content-Type","application/json");c.setDoOutput(true);c.setFixedLengthStreamingMode(b.length);try(OutputStream out=c.getOutputStream()){out.write(b);}}
   int code=c.getResponseCode();if(code<200||code>=300)throw new AccountApi.Error(code,AccountApi.friendly(code));return new JSONObject(OwnLumina.read(c.getInputStream()));
  }finally{c.disconnect();}
 }
 static int fail(Callable r)throws Exception{try{r.call();return 0;}catch(AccountApi.Error e){return e.status;}}
 interface Callable{void call()throws Exception;}
 static boolean image(String base,String token)throws Exception{
  HttpURLConnection c=(HttpURLConnection)new URL(base+"/v1/images/generate").openConnection();
  try{
   byte[] b=new JSONObject().put("model","uria").put("prompt",UriaClient.prompt("красный круг слева")).toString().getBytes(StandardCharsets.UTF_8);
   c.setRequestMethod("POST");c.setDoOutput(true);c.setInstanceFollowRedirects(false);c.setRequestProperty("Authorization","Bearer "+token);c.setRequestProperty("Content-Type","application/json");c.setFixedLengthStreamingMode(b.length);
   try(OutputStream o=c.getOutputStream()){o.write(b);}int status=c.getResponseCode();if(status!=200)throw new AccountApi.Error(status,AccountApi.friendly(status));
   ok("image/png".equals(c.getContentType()));ok("uria".equals(c.getHeaderField("X-Uria-Model")));
   ok(c.getHeaderField("X-Uria-Revision").matches("[a-f0-9]{64}"));ok("32".equals(c.getHeaderField("X-Uria-Width"))&&"32".equals(c.getHeaderField("X-Uria-Height"))&&"32".equals(c.getHeaderField("X-Uria-Steps")));
   try(InputStream in=c.getInputStream();ByteArrayOutputStream out=new ByteArrayOutputStream()){byte[] buf=new byte[4096];int k;while((k=in.read(buf))!=-1)out.write(buf,0,k);return UriaClient.validPng(out.toByteArray());}
  }finally{c.disconnect();}
 }
 public static void main(String[] args)throws Exception{
  String loop="http://127.0.0.1:"+args[0],pw=System.getenv("DUMMY_AUTH_PASSWORD");
  AccountApi a=new AccountApi("https://dummy.onrender.com",(b,m,p,t,x)->http(loop,m,p,t,x));
  a.register("android-user",pw);JSONObject s=a.login("android-user",pw);String tok=s.getString("token");
  ok(a.me(tok).getString("role").equals("user"));ok(a.limits(tok).getInt("limit")==2);
  ok(fail(()->a.selfLimit(tok,true))==403);ok(fail(()->a.setLimit(tok,"dummy-owner",10))==403);ok(fail(()->a.me("cbr_invalid_session_not_real_1234567890"))==401);
  JSONObject payload=new JSONObject().put("model","lumina").put("messages",new JSONArray().put(new JSONObject().put("role","user").put("content","Hello"))).put("max_tokens",128);
  JSONObject first=http(loop,"POST","/v1/chat",tok,payload);ok(OwnLumina.parse(first.toString(),200,tok).contains("ТЕСТОВАЯ ЗАГЛУШКА"));
  ok(image(loop,tok));
  ok(fail(()->http(loop,"POST","/v1/chat",tok,payload))==429);ok(a.limits(tok).getInt("remaining")==0);
  JSONObject owner=a.login("dummy-owner",pw);String ot=owner.getString("token");
  ok(a.me(ot).getString("role").equals("owner"));ok(a.selfLimit(ot,true).getBoolean("unlimited"));
  for(int i=0;i<3;i++)ok(OwnLumina.parse(http(loop,"POST","/v1/chat",ot,payload).toString(),200,ot).contains("ТЕСТОВАЯ ЗАГЛУШКА"));
  ok(a.limits(ot).getBoolean("unlimited"));ok(!a.selfLimit(ot,false).getBoolean("unlimited"));
  a.setLimit(ot,"android-user",3);ok(a.limits(tok).getInt("limit")==3);ok(image(loop,tok));
  a.register("android-block",pw);String bt=a.login("android-block",pw).getString("token");a.block(ot,"android-block");ok(fail(()->a.me(bt))==401);
  a.revoke(tok,s.getString("token_id"));ok(fail(()->a.me(tok))==401);
  System.out.println("ANDROID_REAL_STUB_GATEWAY_HTTP_CHECKS "+n+" PASS; STUB ONLY, NO MODEL INFERENCE");
 }
}