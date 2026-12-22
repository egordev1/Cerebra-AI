package dev.egor.cerebra;
import java.nio.file.*;
class Test {
 public static void main(String[] args)throws Exception{
  Net m=new Net(Files.readAllBytes(Paths.get("assets/model.syn")));
  int count=0;
  for(String row:Files.readAllLines(Paths.get("snapshot/data.tsv"))){
   String[] p=row.split("\t");if(!p[1].equals(m.answer(p[0])))throw new Error(p[0]);count++;
  }
  System.out.println("Verified "+count+" examples");
 }
}
