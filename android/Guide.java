package dev.egor.cerebra;
import java.util.*;
import java.util.function.Function;
public class Guide {
 static String clean(String q){
  return q.toLowerCase(Locale.ROOT).replace('ё','е').replaceAll("[^а-яa-z0-9+#]+"," ").trim();
 }
 static String topic(String q){
  return clean(q).replaceFirst("^(расскажи (мне )?(про |о )?|что такое |объясни |что значит |что за )","").trim();
 }
 static String reply(String q,String name,String data,Function<String,String> infer){
  String key=clean(q);
  ArrayList<String> topics=new ArrayList<>();
  String target=null,canonical=null;int count=0;
  for(String row:data.split("\n")){
   if(row.startsWith("@class "))continue;
   String[] p=row.split("\t",2);if(p.length!=2||p[0].trim().isEmpty()||p[1].trim().isEmpty())continue;
   count++;
   if(clean(p[0]).equals(key)||topic(p[0]).equals(topic(key))){canonical=p[0];target=p[1];}
   String title=p[0],prefix="что такое ";
   if(title.regionMatches(true,0,prefix,0,prefix.length()))title=title.substring(prefix.length()).trim();
   if(!title.isEmpty()&&(!title.equals(p[0])||Character.isUpperCase(title.charAt(0))&&!title.contains(" ")||title.startsWith("Основной язык")))topics.add(title);
  }
  if(key.matches(".*(чему.*(учил|обуч|науч)|что.*(выуч|изуч|знаеш|узнал)|какие.*тем|сколько.*пример|что нового|база знаний).*")){
   Collections.reverse(topics);
   return "Я работаю на Synthesis "+name+". В моей базе "+count+" пар вопросов и ответов.\n\nТемы, о которых можно спросить\n• "+String.join("\n• ",topics.subList(0,Math.min(7,topics.size())))+"\n\nОткрой «База знаний» в меню, чтобы увидеть все примеры.";
  }
  if(key.matches(".*(како[йя].*модел|какую.*модел|что за модел|название модели|ты кто|кто ты|какая ты версия).*"))
    return "Я Cerebra AI. Сейчас выбрана Synthesis "+name+". "+(name.equals("Nano")?"Я получаю обновления весов с GitHub.":"Мои веса встроены в приложение.");
  if(key.equals("что ты умеешь"))return "Я отвечаю по локальной базе и могу перечислить знакомые темы. Спроси «Чему научилась?» или выбери вопрос в базе знаний.";
  if(key.matches("^(здравствуй(те)?|привет(ик)?|добрый (день|вечер)|доброе утро)( cerebra)?$")){canonical="привет";target="Привет! Я Cerebra AI.";}
  if(target==null)return "У меня пока нет проверенного ответа на этот вопрос. Можно выбрать тему в базе знаний или уточнить формулировку.";
  if(topic(canonical).equals("гравитация")&&target.endsWith("лат."))return "Гравитация — притяжение между телами, обладающими массой.\n\nИз справочника Cerebra";
  String raw=null;
  try{raw=infer.apply(canonical);}catch(RuntimeException ignored){/* A valid local answer remains available. */}
  return target.equals(raw)?raw:target+"\n\nИз базы знаний";
 }
 static int tag(String tag){
  return tag.matches("android-[1-9][0-9]{0,8}")?Integer.parseInt(tag.substring(8)):0;
 }
}
