package dev.egor.cerebra;

import android.content.Context;
import android.content.SharedPreferences;
import android.security.keystore.KeyGenParameterSpec;
import android.security.keystore.KeyProperties;
import android.util.Base64;
import org.json.JSONObject;
import java.nio.charset.StandardCharsets;
import java.security.KeyStore;
import java.security.GeneralSecurityException;
import java.util.Arrays;
import javax.crypto.Cipher;
import javax.crypto.KeyGenerator;
import javax.crypto.SecretKey;
import javax.crypto.spec.GCMParameterSpec;

/** Account identifier and narrowly scoped API token encrypted by AndroidKeyStore. */
final class OwnCredentials {
 private final String ALIAS;
 private final String FILE;
 private static final String KEY="encrypted";
 private final byte[] AAD;
 private final SharedPreferences preferences;
 OwnCredentials(Context context){this(context,"lumina");}
 OwnCredentials(Context context,String scope){
  if(!scope.equals("lumina")&&!scope.equals("account")&&!scope.equals("uria"))throw new IllegalArgumentException();
  ALIAS=scope.equals("lumina")?"cerebra.lumina.own.render.v1":"cerebra."+scope+".v1";
  FILE=scope.equals("lumina")?"own_credentials":"own_"+scope+"_credentials";
  AAD=(scope.equals("lumina")?"dev.egor.cerebra/OwnRender/v1":"dev.egor.cerebra/"+scope+"/v1").getBytes(StandardCharsets.UTF_8);
  preferences=context.getApplicationContext().getSharedPreferences(FILE,Context.MODE_PRIVATE);
 }
 static boolean validEndpoint(String value){return OwnLumina.validEndpoint(value);}
 static boolean validToken(String value){return OwnLumina.validToken(value);}
 static final class Credentials{
  final String endpoint,apiToken,revision;
  Credentials(String endpoint,String apiToken,String revision){this.endpoint=endpoint;this.apiToken=apiToken;this.revision=revision;}
 }
 synchronized boolean configured(){return preferences.contains(KEY);}
 private KeyStore keyStore()throws Exception{
  KeyStore keyStore=KeyStore.getInstance("AndroidKeyStore");keyStore.load(null);return keyStore;
 }
 private SecretKey key(boolean create)throws Exception{
  KeyStore ks=keyStore();
  if(ks.containsAlias(ALIAS)){
   java.security.Key key=ks.getKey(ALIAS,null);
   if(!(key instanceof SecretKey))throw new GeneralSecurityException("Invalid credential key");
   return (SecretKey)key;
  }
  if(!create)throw new GeneralSecurityException("Credential key unavailable");
  KeyGenerator gen=KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES,"AndroidKeyStore");
  gen.init(new KeyGenParameterSpec.Builder(ALIAS,KeyProperties.PURPOSE_ENCRYPT|KeyProperties.PURPOSE_DECRYPT)
    .setKeySize(256).setBlockModes(KeyProperties.BLOCK_MODE_GCM)
    .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
    .setRandomizedEncryptionRequired(true).build());
  return gen.generateKey();
 }
 synchronized void save(String endpoint,String token)throws Exception{
  if(!validEndpoint(endpoint)||!validToken(token))throw new IllegalArgumentException("Invalid credentials");
  endpoint=OwnLumina.normalizeEndpoint(endpoint);
  byte[] plaintext=new JSONObject().put("endpoint",endpoint).put("token",token).put("revision",java.util.UUID.randomUUID().toString()).toString().getBytes(StandardCharsets.UTF_8);
  try{
   Cipher cipher=Cipher.getInstance("AES/GCM/NoPadding");
   cipher.init(Cipher.ENCRYPT_MODE,key(true));cipher.updateAAD(AAD);
   byte[] iv=cipher.getIV(), encrypted=cipher.doFinal(plaintext);
   if(iv.length!=12)throw new GeneralSecurityException("Unexpected IV size");
   byte[] blob=new byte[iv.length+encrypted.length];
   System.arraycopy(iv,0,blob,0,iv.length);System.arraycopy(encrypted,0,blob,iv.length,encrypted.length);
   if(!preferences.edit().putString(KEY,Base64.encodeToString(blob,Base64.NO_WRAP)).commit())
    throw new GeneralSecurityException("Credential save failed");
  }finally{Arrays.fill(plaintext,(byte)0);}
 }
 synchronized Credentials load()throws Exception{
  String stored=preferences.getString(KEY,null);
  if(stored==null)throw new GeneralSecurityException("Credentials unavailable");
  byte[] blob=Base64.decode(stored,Base64.NO_WRAP);
  if(blob.length<29||blob.length>2048)throw new GeneralSecurityException("Credential data invalid");
  Cipher cipher=Cipher.getInstance("AES/GCM/NoPadding");
  cipher.init(Cipher.DECRYPT_MODE,key(false),new GCMParameterSpec(128,Arrays.copyOfRange(blob,0,12)));
  cipher.updateAAD(AAD);
  byte[] plaintext=cipher.doFinal(blob,12,blob.length-12);
  try{
   JSONObject data=new JSONObject(new String(plaintext,StandardCharsets.UTF_8));
   String endpoint=data.getString("endpoint"),token=data.getString("token");
   if(!validEndpoint(endpoint)||!validToken(token))throw new GeneralSecurityException("Invalid credentials");
   String revision=data.getString("revision");
   if(!revision.matches("[a-f0-9-]{36}"))throw new GeneralSecurityException("Credential revision invalid");
   return new Credentials(endpoint,token,revision);
  }finally{Arrays.fill(plaintext,(byte)0);}
 }
 synchronized void clear()throws Exception{
  // First discard ciphertext, then key. A failed key deletion cannot resurrect credentials.
  if(!preferences.edit().remove(KEY).commit())throw new GeneralSecurityException("Credential erase failed");
  KeyStore ks=keyStore();if(ks.containsAlias(ALIAS))ks.deleteEntry(ALIAS);
 }
}
