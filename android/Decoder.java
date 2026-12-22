package dev.egor.cerebra;
import java.io.*;
import java.util.*;
import java.nio.*;
import static java.nio.charset.StandardCharsets.UTF_8;
final class Decoder {
 final int d,l;
 final float[][] p;
 final float[][][] cache;
 Decoder(InputStream src,int width,int layers)throws IOException{
  d=width;l=layers;p=new float[5+12*l][];
  cache=new float[l][1024][];
  try(DataInputStream in=new DataInputStream(new BufferedInputStream(src))){
   for(int i=0;i<p.length;i++){
    int size=in.readInt();
    if(size<1||size>4*d*d+1024*d)throw new IOException();
    byte[] b=new byte[size*4];in.readFully(b);
    ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(p[i]=new float[size]);
   }
  }
 }
 float[] norm(float[] x,int i){
  float mean=0,var=0;for(float v:x)mean+=v;mean/=d;
  for(float v:x)var+=(v-mean)*(v-mean);
  float scale=1f/(float)Math.sqrt(var/d+1e-5);
  float[] y=new float[d];
  for(int j=0;j<d;j++)y[j]=(x[j]-mean)*scale*p[i][j]+p[i+1][j];
  return y;
 }
 float[] linear(float[] x,int i){
  float[] w=p[i],y=new float[w.length/x.length];int k=0;
  for(int j=0;j<y.length;j++){
   float sum=0;for(float v:x)sum+=v*w[k++];
   y[j]=i+1<p.length?sum+p[i+1][j]:sum;
  }return y;
 }
 float[] attention(float[] q,int layer,int t){
  float[] y=new float[d],s=new float[t+1];
  cache[layer][t]=q;
  for(int h=0;h<d;h+=32){
   float max=-Float.MAX_VALUE,total=0;
   for(int k=0;k<=t;k++){
    float dot=0;float[] kv=cache[layer][k];
    for(int j=h;j<h+32;j++)dot+=q[j]*kv[d+j];
    s[k]=dot*0.176776695f;max=Math.max(max,s[k]);
   }
   for(int k=0;k<=t;k++)total+=s[k]=(float)Math.exp(s[k]-max);
   for(int k=0;k<=t;k++){
    float a=s[k]/total;float[] kv=cache[layer][k];
    for(int j=h;j<h+32;j++)y[j]+=a*kv[2*d+j];
   }
  }return y;
 }
 int step(int id,int t){
  if(Thread.currentThread().isInterrupted())throw new IllegalStateException();
  float[] x=new float[d];
  for(int j=0;j<d;j++)x[j]=p[0][id*d+j]+p[1][t*d+j];
  for(int layer=0;layer<l;layer++){
   int i=2+12*layer;
   float[] a=linear(attention(linear(norm(x,i),i+2),layer,t),i+4);
   for(int j=0;j<d;j++)x[j]+=a[j];
   float[] z=linear(norm(x,i+6),i+8);
   for(int j=0;j<z.length;j++){
    double u=z[j];z[j]=(float)(0.5*u*(1+Math.tanh(.79788456*(u+.044715*u*u*u))));
   }
   a=linear(z,i+10);
   for(int j=0;j<d;j++)x[j]+=a[j];
  }
  float[] logits=linear(norm(x,2+12*l),4+12*l);
  int best=0;for(int j=1;j<260;j++)if(logits[j]>logits[best])best=j;
  return best;
 }
 String answer(String q){
  byte[] bytes=q.toLowerCase(Locale.ROOT).replaceAll("[?!.]+$","").trim().getBytes(UTF_8);
  if(bytes.length>510)return "Сократи вопрос до 510 байтов.";
  long until=System.nanoTime()+30000000000L;int t=0;step(257,t++);for(byte b:bytes){if(System.nanoTime()>until)return "Превышено время ожидания.";step(b&255,t++);}
  int next=step(258,t++);ByteArrayOutputStream out=new ByteArrayOutputStream();
  while(next<256&&out.size()<512&&t<1024&&System.nanoTime()<until){out.write(next);next=step(next,t++);}
  return new String(out.toByteArray(),UTF_8).trim();
 }
}
