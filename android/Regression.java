package dev.egor.cerebra;
import java.nio.file.*;
class Regression{
 public static void main(String[] args)throws Exception{
 for(String n:new String[]{"Nano","Mini","Core"}){
 String db=new String(Files.readAllBytes(Paths.get(n.equals("Nano")?"assets/data.tsv":"assets/fixed.tsv")),"UTF-8");
 if(!Guide.reply("Привет",n,db,k->"").startsWith("Привет"))throw new Error(n+" greeting");
 if(!Guide.reply("Привет",n,db,k->{throw new IllegalStateException();}).startsWith("Привет"))throw new Error(n+" inference failure");
 if(!Guide.reply("Привет",n,db+"\n\tbroken\nЧто такое \tbroken",k->null).startsWith("Привет"))throw new Error(n+" malformed rows");
 for(String q:new String[]{"Чему научилась ?","чему обучилась ?","Какие темы ты знаешь?"}){
 String s=Guide.reply(q,n,db,k->"овут Cerebra AI.");
 if(!s.contains(n)||!s.contains("Темы")||s.contains("овут Cerebra"))throw new Error(s);
 }
 if(!Guide.reply("какой ты модели?",n,db,k->"").contains(n))throw new Error();
 if(!Guide.reply("что такое Unity ?",n,db,k->"пчусь").startsWith("Unity"))throw new Error();
 if(!Guide.reply("неизвестный вопрос",n,db,k->"").contains("нет проверенного"))throw new Error();
 }
 if(Guide.tag("android-4")!=4||Guide.tag("android-4/abc")!=0||Guide.tag("android-10")<=4)throw new Error();
 System.out.println("Screenshot questions, corrupted outputs, unknown input, release tags OK");
 }
}
