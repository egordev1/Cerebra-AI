package dev.egor.cerebra;


import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.URL;
import java.net.SocketTimeoutException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import javax.net.ssl.HttpsURLConnection;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

class CloudLuminaTest {
 public static void main(String[] args)throws Exception {
  String token="example_test_token_1234567890";
  List<String[]> pairs=new ArrayList<>();
  for(int i=1;i<=5;i++)pairs.add(new String[]{"вопрос"+i,"ответ"+i+(i==5?token:"")});
  JSONObject p=CloudLumina.payload(token,"Привет",pairs);
  if(!p.getString("model").equals(CloudLumina.MODEL)||p.getBoolean("store")||!p.getString("reasoning_effort").equals("low")||p.getInt("max_completion_tokens")!=768)throw new AssertionError("payload");
  JSONArray m=p.getJSONArray("messages");
  if(m.length()!=8 || !m.getJSONObject(1).getString("content").equals("вопрос3") || p.toString().contains(token))throw new AssertionError("history");
  String normal=new JSONObject().put("choices",new JSONArray().put(new JSONObject().put("message",new JSONObject().put("content","Привет! "+token)))).toString();
  if(!CloudLumina.parse(normal,200,token).equals("Привет! [скрыто]"))throw new AssertionError("reply");
  String nested=new JSONObject().put("result",new JSONObject(normal)).toString();
  if(!CloudLumina.parse(nested,200,token).startsWith("Привет!"))throw new AssertionError("nested reply");
  String quota=new JSONObject().put("errors",new JSONArray().put(new JSONObject().put("code",3036).put("message",token))).toString();
  try{CloudLumina.parse(quota,429,token);throw new AssertionError("quota");}catch(CloudLumina.Failure e){if(!e.getMessage().contains("00:00 UTC")||e.getMessage().contains(token))throw new AssertionError("quota safety");}
  String overloaded=new JSONObject().put("error",new JSONObject().put("code",3040)).toString();
  try{CloudLumina.parse(overloaded,429,token);throw new AssertionError("capacity");}catch(CloudLumina.Failure e){if(!e.getMessage().contains("перегружена"))throw new AssertionError("capacity text");}
  try{CloudLumina.reply("https://malicious.test/",token,"hi",null);throw new AssertionError("injection");}catch(CloudLumina.Failure e){}
  try{CloudLumina.payload(token,token,null);throw new AssertionError("token prompt");}catch(CloudLumina.Failure e){}
  try{CloudLumina.response(new java.io.ByteArrayInputStream(new byte[300000]));throw new AssertionError("size");}catch(CloudLumina.Failure e){}
  System.out.println("CloudLumina: request, history, UTF-8 reply, safe token redaction, quota/capacity errors, invalid account, token prompt, response cap PASS");
 }
}

