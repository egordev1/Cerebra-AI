package dev.egor.cerebra;
import java.io.*;
import java.net.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import javax.net.ssl.HttpsURLConnection;
import org.json.*;

/** Direct HTTPS client for a user-configured own Lumina service. No third-party AI API. */
class OwnTest {
 public static void main(String[] args)throws Exception{
  check("https://my-test.onrender.com".equals(OwnLumina.normalizeEndpoint("https://MY-TEST.onrender.com/v1/chat")),"normalized");
  for(String bad:new String[]{"http://x.onrender.com","https://x.onrender.com.evil.example","https://onrender.com","https://x.onrender.com@evil.example","https://foo.bar.onrender.com","https://x.onrender.com:444","https://x.onrender.com/?x=1","https://x.onrender.com/a","https://x.onrender.com#x"})check(OwnLumina.normalizeEndpoint(bad)==null,"bad url "+bad);
  String token="test-token-not-a-real-secret";
  java.util.List<String[]> history=new java.util.ArrayList<>();
  history.add(new String[]{"first","first answer"});history.add(new String[]{"second","second answer"});history.add(new String[]{"third","third "+token});history.add(new String[]{"fourth","fourth answer"});
  JSONObject payload=OwnLumina.payload(token,"hello",history);
  JSONArray messages=payload.getJSONArray("messages");
  check(messages.length()==7,"three context pairs");
  check(messages.getJSONObject(0).getString("content").equals("second"),"oldest dropped");
  check(payload.getString("model").equals("lumina")&&payload.getInt("max_tokens")==128&&!payload.toString().contains(token),"model/budget/no key");
  try{OwnLumina.payload(token,"hello "+token,history);throw new AssertionError("token leak");}catch(OwnLumina.Failure ok){}
  try{OwnLumina.payload(token,"ы".repeat(256),history);throw new AssertionError("oversized");}catch(OwnLumina.Failure ok){}
  String response=new JSONObject().put("model","lumina").put("revision","a".repeat(64)).put("choices",new JSONArray().put(new JSONObject().put("finish_reason","stop").put("message",new JSONObject().put("role","assistant").put("content","hello")))).toString();
  check("hello".equals(OwnLumina.parse(response,200,token)),"reply");
  try{OwnLumina.parse(response.replace("lumina","qwen"),200,token);throw new AssertionError("not own model");}catch(OwnLumina.Failure ok){}
  try{OwnLumina.parse(response.replace("stop","timeout"),200,token);throw new AssertionError("timeout accepted");}catch(OwnLumina.Failure ok){}
  try{OwnLumina.parse(response,302,token);throw new AssertionError("redirect accepted");}catch(OwnLumina.Failure ok){}
  System.out.println("Own endpoint allowlist, request cap & context, token redaction, server reply/revision and errors: PASS");
 }
 static void check(boolean yes,String label){if(!yes)throw new AssertionError(label);}
}

