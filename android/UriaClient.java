package dev.egor.cerebra;
import org.json.*;import java.net.*;import java.io.*;import javax.net.ssl.HttpsURLConnection;
import java.nio.charset.StandardCharsets;import java.util.Locale;
final class UriaClient {
 static String prompt(String raw){if(raw==null||raw.length()>150)return null;String q=raw.trim().toLowerCase(Locale.ROOT).replaceAll("\\s+"," ").replace("зеленый","зелёный").replace("желтый","жёлтый").replace("поцентру","по центру");
 return q.matches("(красный|зелёный|синий|жёлтый) (круг|квадрат|треугольник) (слева|по центру|справа)")?q:null;}
 static byte[] generate(String endpoint,String token,String raw)throws Exception{
  String base=OwnLumina.normalizeEndpoint(endpoint),q=prompt(raw);
  if(base==null||q==null||!OwnLumina.validToken(token)||raw.contains(token))throw new AccountApi.Error(400,"Uria: укажи цвет, форму и положение, например красный круг слева.");
  HttpsURLConnection c=(HttpsURLConnection)new URL(base+"/v1/images/generate").openConnection();
  try{
   byte[] b=new JSONObject().put("model","uria").put("prompt",q).toString().getBytes(StandardCharsets.UTF_8);
   c.setRequestMethod("POST");c.setDoOutput(true);c.setInstanceFollowRedirects(false);c.setUseCaches(false);
   c.setConnectTimeout(15000);c.setReadTimeout(150000);c.setRequestProperty("Authorization","Bearer "+token);c.setRequestProperty("Content-Type","application/json");c.setRequestProperty("Accept","image/png");c.setFixedLengthStreamingMode(b.length);
   try(OutputStream out=c.getOutputStream()){out.write(b);}
   int status=c.getResponseCode();if(status!=200)throw new AccountApi.Error(status,AccountApi.friendly(status));
   String type=c.getContentType(),revision=c.getHeaderField("X-Uria-Revision");
   if(type==null||!type.equalsIgnoreCase("image/png")||!"uria".equals(c.getHeaderField("X-Uria-Model"))||revision==null||!revision.matches("[0-9a-fA-F]{64}")||!"32".equals(c.getHeaderField("X-Uria-Width"))||!"32".equals(c.getHeaderField("X-Uria-Height"))||!"32".equals(c.getHeaderField("X-Uria-Steps")))throw new AccountApi.Error(502,"Сервер не подтвердил реальную генерацию Uria.");
   try(InputStream in=c.getInputStream();ByteArrayOutputStream out=new ByteArrayOutputStream()){
    byte[] buf=new byte[4096];int n;while((n=in.read(buf))!=-1){if(out.size()+n>131072)throw new IOException();out.write(buf,0,n);}byte[] a=out.toByteArray();if(!validPng(a))throw new AccountApi.Error(502,"Неверный PNG.");return a;
   }
  }finally{c.disconnect();}
 }
 static int readInt(byte[] b,int at){return ((b[at]&255)<<24)|((b[at+1]&255)<<16)|((b[at+2]&255)<<8)|(b[at+3]&255);}
 static boolean validPng(byte[] b){
  if(b==null||b.length<45||b.length>131072)return false;
  byte[] sig={(byte)137,80,78,71,13,10,26,10};for(int i=0;i<8;i++)if(b[i]!=sig[i])return false;
  boolean ihdr=false,idat=false;int pos=8;
  while(pos+12<=b.length){int len=readInt(b,pos);if(len<0||len>b.length-pos-12)return false;String type=new String(b,pos+4,4,StandardCharsets.US_ASCII);java.util.zip.CRC32 crc=new java.util.zip.CRC32();crc.update(b,pos+4,len+4);if((int)crc.getValue()!=readInt(b,pos+8+len))return false;
   if(!ihdr){if(!"IHDR".equals(type)||len!=13||readInt(b,pos+8)!=32||readInt(b,pos+12)!=32)return false;ihdr=true;}
   if("IDAT".equals(type))idat=true;
   pos+=12+len;if("IEND".equals(type))return len==0&&idat&&pos==b.length;
  }return false;
 }
}
