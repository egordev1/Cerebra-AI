package dev.egor.cerebra;
import org.json.*;
public final class AccountTest {
 static int n;
 static void ok(boolean b){if(!b)throw new AssertionError("case "+n);n++;}
 public static void main(String[] args)throws Exception{
  String key="cbr_fake_token_1234567890123456789012";
  AccountApi a=new AccountApi("https://test-account.onrender.com",(base,method,path,token,body)->{
   ok(base.equals("https://test-account.onrender.com"));
   if(path.equals("/auth/register")){ok(token==null&&method.equals("POST")&&body.length()==2);return new JSONObject().put("id",1).put("username","dummy");}
   if(path.equals("/auth/login")){ok(token==null&&method.equals("POST")&&body.getString("username").equals("dummy"));return new JSONObject().put("token",key).put("token_type","Bearer").put("token_id","0123456789abcdef0123456789abcdef").put("expires_at",1900000000);}
   ok(key.equals(token));
   if(path.equals("/auth/me"))return new JSONObject().put("account_id",1).put("username","dummy").put("role","owner");
   if(path.equals("/auth/limits"))return new JSONObject().put("unlimited",false).put("limit",10).put("remaining",8).put("used",2).put("window_seconds",60);
   if(path.equals("/owner/limits/self")){ok(body.length()==1&&body.getBoolean("unlimited"));return new JSONObject().put("unlimited",true).put("limit",JSONObject.NULL).put("remaining",JSONObject.NULL).put("used",2).put("window_seconds",60);}
   if(path.equals("/admin/accounts/limits")){ok(body.length()==2&&body.getInt("limit")==20);return new JSONObject().put("limit",20);}
   if(path.equals("/admin/accounts/block")){ok(body.length()==1&&body.getString("username").equals("dummy2"));return new JSONObject().put("blocked",true);}
   if(path.equals("/auth/tokens/revoke")){ok(body.length()==1&&body.has("token_id"));return new JSONObject().put("revoked",true);}
   throw new AssertionError(path);
  });
  a.register("dummy","not-a-live-password");JSONObject session=a.login("dummy","not-a-live-password");ok(session.getString("token").equals(key));ok(a.me(key).getString("role").equals("owner"));ok(a.limits(key).getInt("remaining")==8);ok(a.selfLimit(key,true).getBoolean("unlimited"));a.setLimit(key,"dummy2",20);a.block(key,"dummy2");a.revoke(key,session.getString("token_id"));
  ok(AccountApi.base("http://test.onrender.com")==null);ok(AccountApi.base("https://example.org")==null);
  boolean refused=false;try{AccountApi.validateLimits(new JSONObject().put("unlimited",false));}catch(AccountApi.Error e){refused=true;}ok(refused);
  refused=false;try{new AccountApi("https://test.onrender.com",(b,m,p,t,x)->{throw new AccountApi.Error(403,AccountApi.friendly(403));}).selfLimit(key,true);}catch(AccountApi.Error e){refused=e.status==403;}ok(refused);
  ok(UriaClient.prompt("Красный круг слева").equals("красный круг слева"));ok(UriaClient.prompt("unrecognized")==null);ok(!UriaClient.validPng(new byte[50]));
  System.out.println("ACCOUNT_CLIENT_CHECKS "+n+" PASS");
 }
}