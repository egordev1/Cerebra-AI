package dev.egor.cerebra;
import java.io.*;
import java.util.*;
public final class Net {
 final int n;
 final String[] tokens;
 final float[][] x,w;
 final Map<String,Integer> ids=new HashMap<>();
 Net(byte[] bytes)throws IOException{
  BufferedReader in=new BufferedReader(new InputStreamReader(new ByteArrayInputStream(bytes),"UTF-8"));
  String header=in.readLine();
  if(header==null||!header.startsWith("SYN2 "))throw new IOException();
  n=Integer.parseInt(header.substring(5).trim());
  if(n<2||n>4096)throw new IOException();
  tokens=new String[n];
  for(int i=0;i<n;i++){
   String s=in.readLine();
   if(s==null||s.length()<2||!s.startsWith("\"")||!s.endsWith("\""))throw new IOException();
   s=s.substring(1,s.length()-1).replace("\\\"","\"").replace("\\\\","\\");
   if((i==0)!=s.isEmpty()||ids.put(s,i)!=null)throw new IOException();
   tokens[i]=s;
  }
  x=matrix(in,2*n+65);w=matrix(in,n);
  if(in.readLine()!=null)throw new IOException();
 }
 static float[][] matrix(BufferedReader in,int rows)throws IOException{
  float[][] a=new float[rows][48];
  for(float[] row:a){
   String line=in.readLine();if(line==null)throw new EOFException();
   StringTokenizer st=new StringTokenizer(line);
   if(st.countTokens()!=48)throw new IOException();
   for(int j=0;j<48;j++){
    float f=Float.parseFloat(st.nextToken());
    if(!(Math.abs(f)<=100))throw new IOException();
    row[j]=f;
   }
  }
  return a;
 }
 String answer(String q){
  String[] words=q.toLowerCase(Locale.ROOT).replaceAll("[?!.,]"," ").trim().split("\\s+");
  int[] v=new int[words.length];
  for(int i=0;i<v.length;i++){
   Integer k=ids.get(words[i]);if(k==null||k==0)return "Этой темы я пока не знаю. Попробуй «Гравитация» или «Что такое Unity?».";
   v[i]=k;
  }
  StringBuilder out=new StringBuilder();int prev=0;
  float scale=1f/(float)Math.sqrt(v.length);
  float[] h=new float[48];
  for(int pos=0;pos<64;pos++){
   for(int j=0;j<48;j++){
    float a=x[n+prev][j]+x[2*n+pos][j];
    for(int k:v)a+=x[k][j]*scale;
    h[j]=(float)Math.tanh(a);
   }
   float best=-Float.MAX_VALUE;int next=0;
   for(int k=0;k<n;k++){
    float score=0;for(int j=0;j<48;j++)score+=h[j]*w[k][j];
    if(score>best){best=score;next=k;}
   }
   if(next==0)break;
   if(pos>0)out.append(' ');out.append(tokens[next]);prev=next;
  }
  return out.length()==0?"Пока не знаю ответа.":out.toString();
 }
}
