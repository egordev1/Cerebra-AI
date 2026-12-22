package dev.egor.cerebra;
import java.nio.file.*;
class Test {
 public static void main(String[] args)throws Exception{
  Net m=new Net(Files.readAllBytes(Paths.get("assets/model.syn")));
  int count=0;
  for(String row:Files.readAllLines(Paths.get("snapshot/data.tsv"))){
   String[] p=row.split("\t");if(!p[1].equals(m.answer(p[0])))throw new Error(p[0]);count++;
  }
  for(String name:new String[]{"mini","core"}){boolean mini=name.equals("mini");Decoder d=new Decoder(new java.io.FileInputStream("assets/"+name+".bin"),mini?128:256,mini?5:6);for(String q:new String[]{"Привет","Что такое Unity?"}){String a=d.answer(q);System.out.println(name+" "+a);if(!a.equals(m.answer(q)))throw new Error(name);}}
  System.out.println("Verified "+count+" examples");
 }
}
