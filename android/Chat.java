package dev.egor.cerebra;
import java.util.ArrayList;
import android.app.*;
import android.content.*;
import android.graphics.drawable.*;
import android.os.*;
import android.view.*;
import android.widget.*;
import android.text.InputFilter;
import java.io.*;
import java.net.*;
import java.util.concurrent.*;
import org.json.*;
public class Chat extends Activity {
 void checkRelease(){
  new Thread(()->{
   try{
    java.net.HttpURLConnection c=(java.net.HttpURLConnection)new URL("https://api.github.com/repos/egordev1/Cerebra-AI/releases/latest").openConnection();
    c.setInstanceFollowRedirects(false);c.setConnectTimeout(5000);c.setReadTimeout(6000);c.setUseCaches(false);
    c.setRequestProperty("User-Agent","CerebraAndroid");
    if(c.getResponseCode()!=200)return;
    JSONObject release=new JSONObject(new String(read(c.getInputStream()),"UTF-8"));
    String tag=release.getString("tag_name");
    if(!tag.matches("android-[0-9]{1,9}")||release.optBoolean("draft")||release.optBoolean("prerelease"))return;
    int newer=Integer.parseInt(tag.substring(8));
    if(newer<=getPackageManager().getPackageInfo(getPackageName(),0).versionCode)return;
    JSONArray files=release.getJSONArray("assets");
    for(int k=0;k<files.length();k++){
     JSONObject f=files.getJSONObject(k);
     if(!"Cerebra.apk".equals(f.getString("name"))||f.optLong("size")<10000)continue;
     runOnUiThread(()->{
      if(isFinishing()||isDestroyed())return;
      AlertDialog dialog=new AlertDialog.Builder(this).setTitle("Обновление Cerebra AI")
       .setMessage("Доступна сборка "+newer+". Скачай APK с GitHub и подтверди установку в Android.")
       .setCancelable(false).setNegativeButton("Выйти",(d,i)->finish()).setPositiveButton("Скачать",null).create();
      dialog.show();dialog.getButton(-1).setOnClickListener(v->link("releases/download/"+tag+"/Cerebra.apk"));
     });return;
    }
   }catch(Exception unavailable){/* Offline use stays available. */}
  }).start();
 }
 final ExecutorService exec=Executors.newSingleThreadExecutor();
 LinearLayout root,thread; ScrollView scroll; TextView status;EditText input;
 Net model; JSONArray history; SharedPreferences prefs;
 int dp(int a){return Math.round(a*getResources().getDisplayMetrics().density);}
 LinearLayout box(int direction){
  LinearLayout b=new LinearLayout(this);b.setOrientation(direction);b.setGravity(Gravity.CENTER_VERTICAL);return b;
 }
 TextView label(String s,int size,int color){
  TextView t=new TextView(this);t.setText(s);t.setTextSize(size);t.setTextColor(color);t.setPadding(dp(10),dp(10),dp(10),dp(10));return t;
 }
 void bg(View v,int c){GradientDrawable g=new GradientDrawable();g.setColor(c);g.setCornerRadius(dp(18));v.setBackground(g);}
 final int mint=0xff87eed4,white=0xfff0f3f4,gray=0xff9aa7ad;
 final String[] names={"Nano","Mini","Core"};
 final String repo="https://github.com/egordev1/Cerebra-AI/";
 int selected,loaded=-1;
 boolean busy;
 Decoder decoder;
 TextView picker,go;
 String examples="",fixed="",state="Загрузка…";
 int icon;
 ImageView avatar(int size){
  ImageView i=new ImageView(this);i.setImageResource(icon);
  i.setLayoutParams(new LinearLayout.LayoutParams(dp(size),dp(size)));
  return i;
 }
 void add(String q,String a,String name){
  TextView u=label(q,16,white);bg(u,0xff292b2e);u.setMaxWidth((int)(getResources().getDisplayMetrics().widthPixels*.8));
  LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(-2,-2);lp.gravity=Gravity.END;lp.setMargins(0,dp(14),0,dp(10));thread.addView(u,lp);
  LinearLayout by=box(0);by.addView(avatar(26));by.addView(label(name,12,gray));thread.addView(by);
  TextView t=label(a,17,white);t.setPadding(dp(7),dp(2),dp(7),dp(16));t.setLineSpacing(dp(4),1f);t.setTextIsSelectable(true);thread.addView(t);
  scroll.post(()->scroll.fullScroll(View.FOCUS_DOWN));
 }
 void render(){
  thread.removeAllViews();
  if(history.length()==0){
   LinearLayout empty=box(1);empty.setGravity(Gravity.CENTER_HORIZONTAL);empty.setPadding(0,dp(66),0,dp(12));thread.addView(empty);
   empty.addView(avatar(76));
   TextView hello=label("О чём поговорим?",22,white);hello.setTypeface(null,1);empty.addView(hello);

   for(String q:new String[]{"Что такое Unity?","Как тебя зовут?","Что такое Collider?"}){
    TextView t=label(q,15,0xffc7cfce);
    LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(-2,-2);lp.topMargin=dp(3);empty.addView(t,lp);
    t.setOnClickListener(v->send(q));
   }
  }
  for(int i=0;i<history.length();i++){JSONArray p=history.optJSONArray(i);if(p!=null)add(p.optString(0),p.optString(1),p.optString(2));}
 }
 void refresh(){
  picker.setText("Synthesis "+names[selected]+"  ⌄");
  status.setVisibility(busy?View.VISIBLE:View.GONE);status.setText(busy?"Генерация…":selected==0?state:"Встроенная модель · 14 примеров");
  go.setEnabled(!busy);go.setAlpha(busy?.45f:1f);
 }
 void send(String raw){
  String q=raw.trim();if(busy||q.isEmpty())return;
  int id=selected;Net nano=model;if(id==0&&nano==null){status.setVisibility(View.VISIBLE);status.setText("Подожди загрузку Nano");return;}
  busy=true;refresh();input.setText("");
  exec.execute(()->{
   String a;
   try{
    if(id==0)a=nano.answer(q);
    else{
     if(loaded!=id){
      loaded=-1;decoder=null;
      decoder=new Decoder(getAssets().open(id==1?"mini.bin":"core.bin"),id==1?128:256,id==1?5:6);loaded=id;
     }
     a=decoder.answer(q);
    }
   }catch(Exception e){a="Не удалось выполнить запрос. Попробуй другую модель.";}
   final String answer=a.isEmpty()?"Нет ответа. Попробуй другую формулировку.":a;
   runOnUiThread(()->{
    if(isDestroyed())return;busy=false;refresh();
    if(history.length()==0)thread.removeAllViews();
    history.put(new JSONArray().put(q).put(answer).put(names[id]));
    if(history.length()>80){history.remove(0);render();}else add(q,answer,names[id]);
    prefs.edit().putString("chat",history.toString()).apply();
   });
  });
 }
 void link(String path){
  try{startActivity(new android.content.Intent(android.content.Intent.ACTION_VIEW,android.net.Uri.parse(repo+path)));}
  catch(Exception e){Toast.makeText(this,"Нет браузера",Toast.LENGTH_SHORT).show();}
 }
 void knowledge(){
  final String source=selected==0?examples:fixed;
  if(source.isEmpty()){Toast.makeText(this,"Загружаю примеры",Toast.LENGTH_SHORT).show();return;}
  Dialog d=new Dialog(this,android.R.style.Theme_Material_NoActionBar);
  LinearLayout page=box(1);page.setBackgroundColor(0xff101416);page.setPadding(dp(10),dp(10),dp(10),dp(10));d.setContentView(page);
  TextView back=label("‹   Данные обучения   /   "+names[selected],19,mint);back.setOnClickListener(v->d.dismiss());page.addView(back);
  ArrayList<String> all=new ArrayList<>();int classes=0;
  for(String row:source.split("\n")){
   if(!row.contains("\t"))continue;
   if(row.startsWith("@class ")){classes++;all.add("Тип фразы · "+row.substring(7).replace("\t","  →  "));}
   else all.add(0,row.replace("\t","\n"));
  }
  page.addView(label((all.size()-classes)+" ответов · "+classes+" примеров классификации",14,white));
  EditText search=new EditText(this);search.setHint("Поиск по вопросам и ответам");search.setSingleLine();page.addView(search);
  ListView list=new ListView(this);ArrayList<String> shown=new ArrayList<>(all);
  ArrayAdapter<String> adapter=new ArrayAdapter<>(this,android.R.layout.simple_list_item_1,shown);list.setAdapter(adapter);
  search.addTextChangedListener(new android.text.TextWatcher(){
   public void beforeTextChanged(CharSequence s,int a,int b,int c){}
   public void onTextChanged(CharSequence s,int a,int b,int c){}
   public void afterTextChanged(android.text.Editable s){
    shown.clear();for(String r:all)if(r.toLowerCase(java.util.Locale.ROOT).contains(s.toString().toLowerCase(java.util.Locale.ROOT)))shown.add(r);adapter.notifyDataSetChanged();
   }
  });
  list.setOnItemClickListener((parent,v,i,j)->{String item=shown.get(i);if(item.contains("\n")){input.setText(item.split("\n")[0]);d.dismiss();}});
  page.addView(list,new LinearLayout.LayoutParams(-1,0,1));
  TextView src=label("Источники Nano на GitHub  ↗",15,mint);src.setOnClickListener(v->link("blob/cerebra-weights/sources.txt"));page.addView(src);
  d.show();
 }
 byte[] read(InputStream src)throws IOException{
  try(InputStream in=src;ByteArrayOutputStream o=new ByteArrayOutputStream()){
   byte[] b=new byte[8192];int n;while((n=in.read(b))!=-1){if(o.size()+n>8000000)throw new IOException();o.write(b,0,n);}return o.toByteArray();
  }
 }
 byte[] download(String path)throws Exception{
  URLConnection c=new URL("https://raw.githubusercontent.com/egordev1/Cerebra-AI/cerebra-weights/"+path).openConnection();
  c.setConnectTimeout(6000);c.setReadTimeout(10000);c.setUseCaches(false);
  return read(c.getInputStream());
 }
 boolean syncing;
 void update(){
  if(syncing)return;syncing=true;state="Синхронизация Nano…";refresh();
  exec.execute(()->{
   try{
    byte[] bytes=download("model.syn");Net n=new Net(bytes);
    String data=new String(download("data.tsv"),"UTF-8");
    if(data.length()>500000||data.split("\n").length>5000||!n.answer("привет").contains("Cerebra")||!data.contains("\t"))throw new IOException();
    long deadline=System.nanoTime()+12000000000L;for(String line:data.split("\n")){
     if(System.nanoTime()>deadline||line.length()>8192)throw new IOException();String[] pair=line.split("\t");if(pair.length!=2||!n.answer(pair[0]).equals(pair[1].trim()))throw new IOException();
    }
    android.util.AtomicFile f=new android.util.AtomicFile(new File(getFilesDir(),"chat.syn"));
    FileOutputStream out=f.startWrite();try{out.write(bytes);f.finishWrite(out);}catch(IOException e){f.failWrite(out);throw e;}
    prefs.edit().putString("data",data).apply();
    runOnUiThread(()->{syncing=false;model=n;examples=data;state="Nano обновлена · GitHub";refresh();});
   }catch(Exception e){runOnUiThread(()->{syncing=false;state="Nano · локальная копия";refresh();});}
  });
 }
 void menu(){
  new AlertDialog.Builder(this).setTitle("Cerebra AI · 0.3").setItems(new String[]{"Данные обучения","Обновить Nano · "+state,"Запуски обучения ↗","Очистить чат","История весов ↗","Источники Nano ↗","Версии APK ↗"},(d,i)->{
   if(i==4)link("commits/cerebra-weights/");
   if(i==5)link("blob/cerebra-weights/sources.txt");
   if(i==6)link("releases");
   if(i==0)knowledge();if(i==1)update();if(i==2)link("actions/workflows/learn.yml");
   if(i==3&&!busy)new AlertDialog.Builder(this).setMessage("Удалить переписку?").setNegativeButton("Отмена",null).setPositiveButton("Удалить",(a,b)->{history=new JSONArray();prefs.edit().remove("chat").apply();render();}).show();
  }).show();
 }
 public void onCreate(Bundle b){
  super.onCreate(b);checkRelease();prefs=getSharedPreferences("private",0);selected=prefs.getInt("model",0);
  getWindow().setStatusBarColor(0xff101112);getWindow().setNavigationBarColor(0xff101112);
  icon=getApplicationInfo().icon;
  try{history=new JSONArray(prefs.getString("chat","[]"));}catch(Exception e){history=new JSONArray();}
  root=box(1);root.setPadding(dp(12),dp(4),dp(12),dp(14));root.setBackgroundColor(0xff101112);setContentView(root);
  LinearLayout top=box(0);root.addView(top);
  TextView more=label("☰",18,white);more.setGravity(Gravity.CENTER);more.setContentDescription("Меню");more.setOnClickListener(v->menu());top.addView(more,dp(54),dp(48));
  picker=label("",16,white);picker.setGravity(Gravity.CENTER);
  top.addView(picker,new LinearLayout.LayoutParams(0,-2,1));
  picker.setOnClickListener(v->new AlertDialog.Builder(this).setTitle("Выбери модель").setSingleChoiceItems(new String[]{"1 Nano · обновляется с GitHub","2 Mini · 1,19 млн параметров","2 Core · 5,13 млн параметров"},selected,(d,i)->{selected=i;prefs.edit().putInt("model",i).apply();refresh();d.dismiss();}).show());
  TextView info=label("База",14,mint);info.setOnClickListener(v->knowledge());info.setGravity(Gravity.CENTER);info.setPadding(0,0,0,0);top.addView(info,dp(54),dp(48));
  status=label("",12,gray);status.setPadding(0,0,0,dp(6));status.setGravity(Gravity.CENTER);root.addView(status);
  scroll=new ScrollView(this);thread=box(1);scroll.addView(thread);root.addView(scroll,new LinearLayout.LayoutParams(-1,0,1));
  LinearLayout bottom=box(0);bg(bottom,0xff212325);bottom.setPadding(dp(6),dp(6),dp(6),dp(6));root.addView(bottom);
  input=new EditText(this);input.setHint("Сообщение…");input.setTextSize(16);input.setSingleLine();input.setBackground(null);input.setPadding(dp(10),dp(8),dp(6),dp(8));input.setFilters(new InputFilter[]{new InputFilter.LengthFilter(400)});
  bottom.addView(input,new LinearLayout.LayoutParams(0,-2,1));go=label("↑",20,0xff102120);go.setGravity(Gravity.CENTER);go.setPadding(0,0,0,0);go.setContentDescription("Отправить");bg(go,mint);((GradientDrawable)go.getBackground()).setShape(GradientDrawable.OVAL);bottom.addView(go,dp(42),dp(42));
  go.setOnClickListener(v->send(input.getText().toString()));input.setImeOptions(4);input.setOnEditorActionListener((v,i,e)->{send(input.getText().toString());return true;});

  render();refresh();
  exec.execute(()->{try{
   fixed=new String(read(getAssets().open("fixed.tsv")),"UTF-8");
   String data=new String(read(getAssets().open("data.tsv")),"UTF-8");
   Net n;
   try{n=new Net(read(openFileInput("chat.syn")));data=prefs.getString("data",data);}catch(Exception e){n=new Net(read(getAssets().open("model.syn")));}
   final Net local=n;final String rows=data;
   runOnUiThread(()->{model=local;examples=rows;update();});
  }catch(Exception e){runOnUiThread(()->{status.setVisibility(View.VISIBLE);status.setText("Ошибка загрузки модели");});}});
 }
 protected void onDestroy(){exec.shutdownNow();super.onDestroy();}
}
