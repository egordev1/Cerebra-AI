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
 static final int BUILD=6;
 boolean checking;long checked;String releaseState="Проверить обновления";
 int latest=0;TextView banner;
 int latestCode()throws Exception{
  try{
   HttpURLConnection c=(HttpURLConnection)new URL(repo+"releases/latest").openConnection();
   c.setInstanceFollowRedirects(false);c.setConnectTimeout(5000);c.setReadTimeout(6000);c.setUseCaches(false);
   c.setRequestProperty("User-Agent","CerebraAndroid/0.6");
   int rc=c.getResponseCode();String loc=c.getHeaderField("Location");c.disconnect();
   if(rc>=300&&rc<400&&loc!=null){
    int code=Guide.tag(loc.substring(loc.lastIndexOf('/')+1));
    if(code>0)return code;
   }
  }catch(Exception ignored){}
  HttpURLConnection api=(HttpURLConnection)new URL("https://api.github.com/repos/egordev1/Cerebra-AI/releases/latest").openConnection();
  api.setConnectTimeout(5000);api.setReadTimeout(6000);api.setUseCaches(false);api.setRequestProperty("User-Agent","CerebraAndroid/0.6");
  try{
   JSONObject r=new JSONObject(new String(read(api.getInputStream()),"UTF-8"));
   JSONArray files=r.getJSONArray("assets");
   for(int i=0;i<files.length();i++)if(files.getJSONObject(i).getString("name").equals("Cerebra.apk"))return Guide.tag(r.getString("tag_name"));
   throw new IOException();
  }finally{api.disconnect();}
 }
 void toast(String msg){Toast.makeText(this,msg,Toast.LENGTH_LONG).show();}
 void checkRelease(boolean manual){
  if(checking){if(manual)toast("Проверяю GitHub…");return;}
  if(!manual&&checked!=0&&SystemClock.elapsedRealtime()-checked<60000)return;
  checking=true;checked=SystemClock.elapsedRealtime();
  if(manual)toast("Проверяю GitHub…");
  new Thread(()->{
   int result=0;
   try{result=latestCode();}catch(Exception ignored){}
   final int code=result;
   runOnUiThread(()->{
    if(isDestroyed()||isFinishing())return;
    checking=false;
    if(code>BUILD)latest=code;
    releaseState=latest>BUILD?"Скачать сборку "+latest:code>0?"Установлена последняя версия":"GitHub недоступен · повторить";
    if(latest>BUILD){
     banner.setVisibility(View.VISIBLE);banner.setText("Доступна сборка "+latest+"   ·   Скачать APK  ↗");
     if(manual)link("releases/download/android-"+latest+"/Cerebra.apk");
    }else if(manual)toast(releaseState);
   });
  }).start();
 }
 protected void onResume(){super.onResume();checkRelease(false);}
 JSONArray archive;
 void save(){
  prefs.edit().putString("chat",history.toString()).putString("archive",archive.toString()).apply();
 }
 void switchChat(int index){
  if(busy){toast("Дождись ответа");return;}
  JSONArray next=index<0?new JSONArray():archive.optJSONArray(index);
  if(index>=0)archive.remove(index);
  if(history.length()>0)archive.put(history);
  history=next;input.setText("");save();render();
 }
 Dialog sheet(boolean side){
  Dialog d=new Dialog(this,android.R.style.Theme_Material_Dialog_NoActionBar);
  Window w=d.getWindow();w.setBackgroundDrawable(new ColorDrawable(0x00000000));
  w.setGravity(side?Gravity.START:Gravity.BOTTOM);w.setDimAmount(.58f);
  d.setCanceledOnTouchOutside(true);return d;
 }
 LinearLayout page(Dialog d,boolean side){
  ScrollView sc=new ScrollView(this);sc.setFillViewport(true);sc.setBackgroundColor(0xff19191b);
  LinearLayout list=box(1);list.setGravity(Gravity.TOP);list.setPadding(dp(13),dp(22),dp(13),dp(24));sc.addView(list);
  d.setContentView(sc);d.show();
  d.getWindow().setLayout(side?Math.min(dp(348),(int)(getResources().getDisplayMetrics().widthPixels*.86)):-1,side?-1:-2);
  return list;
 }
 void action(Dialog d,LinearLayout list,String title,Runnable run){
  TextView t=label(title,16,white);t.setMinHeight(dp(48));t.setGravity(Gravity.CENTER_VERTICAL);t.setMaxLines(2);t.setEllipsize(android.text.TextUtils.TruncateAt.END);
  t.setOnClickListener(v->{d.dismiss();run.run();});list.addView(t,-1,-2);
 }
 void heading(LinearLayout list,String s){
  TextView t=label(s,13,gray);t.setPadding(dp(10),dp(22),dp(10),dp(5));list.addView(t);
 }
 void choose(){luminaSettings();}
 void menu(){
  Dialog d=sheet(true);LinearLayout list=page(d,true);
  LinearLayout brand=box(0);brand.addView(avatar(44));brand.addView(label("Cerebra AI",21,white));list.addView(brand);
  action(d,list,"＋   Новый чат",()->switchChat(-1));
  heading(list,"Диалоги");
  if(history.length()>0){TextView t=label(history.optJSONArray(0).optString(0),15,white);t.setMaxLines(1);t.setEllipsize(android.text.TextUtils.TruncateAt.END);bg(t,0xff313135);list.addView(t,-1,-2);}
  if(archive.length()==0&&history.length()==0)list.addView(label("Пока нет сообщений",14,gray));
  for(int i=archive.length()-1;i>=0;i--){
   final int k=i;action(d,list,archive.optJSONArray(i).optJSONArray(0).optString(0),()->switchChat(k));
  }
  if(history.length()>0)action(d,list,"Удалить текущий чат",()->{
   if(busy)return;
   new AlertDialog.Builder(this).setMessage("Удалить только этот диалог?").setNegativeButton("Отмена",null).setPositiveButton("Удалить",(a,b)->{history=new JSONArray();save();render();}).show();
  });
  heading(list,"Lumina");
  action(d,list,"Файлы модели · 1,12 ГБ",this::luminaSettings);
  heading(list,"Приложение  ·  0.6");
  action(d,list,latest>BUILD?releaseState:"Проверить обновления",()->checkRelease(true));
  action(d,list,"Все выпуски  ↗",()->link("releases"));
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
 void bg(View v,int c){GradientDrawable g=new GradientDrawable();g.setColor(c);g.setCornerRadius(dp(22));v.setBackground(g);}
 final int mint=0xff87eed4,white=0xfff0f3f4,gray=0xff9aa7ad;
 final String[] names={"Nano","Mini","Core","Lumina"};
 final String repo="https://github.com/egordev1/Cerebra-AI/";
 int selected,loaded=-1;
 boolean busy;
 // Access native handle only from the serial inference executor.
 long luminaHandle;
 final ExecutorService luminaNetwork=Executors.newSingleThreadExecutor();
 volatile boolean luminaCancel;
 boolean luminaDownloading;
 int luminaPercent;
 File luminaFile(){return Lumina.model(getFilesDir());}
 String luminaStatus(){
  if(!Lumina.AVAILABLE)return "Lumina · не поддерживается этой сборкой";
  if(luminaDownloading)return "Lumina · загрузка "+luminaPercent+"%";
  return Lumina.ready(luminaFile())?"Lumina · локальная модель":"Lumina · требуется загрузка 1,12 ГБ";
 }
 void closeLumina(){
  if(luminaHandle!=0){long h=luminaHandle;luminaHandle=0;try{Lumina.close(h);}catch(RuntimeException|LinkageError e){android.util.Log.w("Cerebra","Lumina close failed",e);}}
 }
 void luminaSettings(){
  if(!Lumina.AVAILABLE){toast("Lumina недоступна на этой сборке или архитектуре телефона");return;}
  if(luminaDownloading){
   new AlertDialog.Builder(this).setTitle("Загрузка Lumina").setMessage(luminaPercent+"%").setNegativeButton("Продолжить",null)
    .setPositiveButton("Отменить загрузку",(d,w)->{luminaCancel=true;toast("Останавливаю загрузку…");}).show();return;
  }
  if(Lumina.ready(luminaFile())){
   new AlertDialog.Builder(this).setTitle("Synthesis Lumina")
    .setMessage("Qwen2.5-1.5B-Instruct (Apache 2.0), локальные ответы. Размер модели 1,12 ГБ. Весовая модель независима от экспериментальных систем обучения.")
    .setNegativeButton("Закрыть",null)
    .setPositiveButton("Удалить модель",(d,w)->{
     if(busy){toast("Дождись завершения ответа");return;}
     busy=true;refresh();exec.execute(()->{closeLumina();boolean deleted=luminaFile().delete();
      runOnUiThread(()->{if(isDestroyed())return;busy=false;refresh();toast(deleted?"Модель удалена":"Не удалось удалить файл модели");});});
    }).show();return;
  }
  new AlertDialog.Builder(this).setTitle("Загрузить Synthesis Lumina?")
   .setMessage("Скачается 1,12 ГБ из Hugging Face на телефон. Рекомендуется Wi-Fi; мобильный интернет может расходовать тариф. Для загрузки нужно не менее 1,2 ГБ свободного места; для генерации нужна оперативная память. После загрузки ответы формируются локально, история не передаётся на сервер.")
   .setNegativeButton("Не сейчас",null).setPositiveButton("Загрузить",(d,w)->startLuminaDownload()).show();
 }
 void startLuminaDownload(){
  if(luminaDownloading||!Lumina.AVAILABLE||Lumina.ready(luminaFile()))return;
  luminaDownloading=true;luminaCancel=false;luminaPercent=0;refresh();
  luminaNetwork.execute(()->{
   String result="Модель Lumina готова";
   try{Lumina.download(luminaFile(),p->runOnUiThread(()->{if(!isDestroyed()){luminaPercent=p;refresh();}}),()->luminaCancel);}
   catch(Exception e){android.util.Log.w("Cerebra","Lumina download failed",e);result=luminaCancel?"Загрузка отменена":"Не удалось загрузить Lumina. Проверь интернет и свободное место.";}
   final String message=result;
   runOnUiThread(()->{if(isDestroyed())return;luminaDownloading=false;refresh();toast(message);});
  });
 }
 String askLumina(String prompt){
  try{
   if(luminaHandle==0)luminaHandle=Lumina.open(luminaFile().getAbsolutePath(),Lumina.CONTEXT,Math.max(1,Math.min(4,Runtime.getRuntime().availableProcessors())));
   if(luminaHandle==0)throw new IllegalStateException("Model load failed");
   String answer=Lumina.reply(luminaHandle,prompt,Lumina.MAX_TOKENS);
   if(answer==null||answer.trim().isEmpty())throw new IllegalStateException("Empty model output");
   return answer.trim();
  }catch(RuntimeException|LinkageError e){
   android.util.Log.w("Cerebra","Lumina inference failed",e);closeLumina();return "Не удалось выполнить запрос Lumina. Возможно, не хватает оперативной памяти.";
  }
 }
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
  TextView u=label(q,16,white);u.setPadding(dp(16),dp(11),dp(16),dp(11));bg(u,0xff2b2b2e);u.setMaxWidth((int)(getResources().getDisplayMetrics().widthPixels*.8));
  LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(-2,-2);lp.gravity=Gravity.END;lp.setMargins(0,dp(14),0,dp(10));thread.addView(u,lp);
  LinearLayout by=box(0);by.addView(avatar(30));by.addView(label(name,12,gray));thread.addView(by);
  TextView t=label(a,17,white);t.setPadding(dp(7),dp(4),dp(7),dp(8));t.setLineSpacing(dp(4),1f);t.setTextIsSelectable(true);thread.addView(t);
  LinearLayout tools=box(0);thread.addView(tools);
  TextView copy=label("Копировать",13,gray),again=label("Повторить",13,gray);
  copy.setOnClickListener(v->{getSystemService(ClipboardManager.class).setPrimaryClip(ClipData.newPlainText("Cerebra",a));toast("Ответ скопирован");});
  again.setOnClickListener(v->send(q));tools.addView(copy);tools.addView(again);
  scroll.post(()->scroll.scrollTo(0,thread.getHeight()));
 }
 void render(){
  thread.removeAllViews();
  if(history.length()==0){
   LinearLayout empty=box(1);empty.setGravity(Gravity.CENTER_HORIZONTAL);empty.setPadding(0,dp(76),0,dp(12));thread.addView(empty);
   empty.addView(avatar(66));
   TextView hello=label("Чем могу помочь?",25,white);hello.setTypeface(null,1);empty.addView(hello);

   for(String q:new String[]{"Какие темы ты знаешь?","Что такое Unity?","Расскажи про гравитацию"}){
    TextView t=label(q,15,0xffdedee0);t.setPadding(dp(16),dp(12),dp(16),dp(12));bg(t,0xff222224);
    LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(-2,-2);lp.topMargin=dp(9);empty.addView(t,lp);
    t.setOnClickListener(v->send(q));
   }
  }
  for(int i=0;i<history.length();i++){JSONArray p=history.optJSONArray(i);if(p!=null)add(p.optString(0),p.optString(1),p.optString(2));}
 }
 void refresh(){
  picker.setText("Cerebra  Lumina");picker.setEnabled(!busy);
  status.setVisibility(busy||selected==3?View.VISIBLE:View.GONE);status.setText(busy?"Генерация…":selected==3?luminaStatus():selected==0?state:"Встроенная модель · 51 пример");
  go.setEnabled(!busy);go.setAlpha(busy?.45f:1f);
 }
 void send(String raw){
  String q=raw.trim();if(busy||q.isEmpty())return;
  int id=selected;Net nano=model;
  if(id==3&&(!Lumina.AVAILABLE||!Lumina.ready(luminaFile()))){luminaSettings();return;}
  if(id!=3&&nano==null){status.setVisibility(View.VISIBLE);status.setText("Подожди загрузку Nano");return;}
  String rows=id==0?examples:fixed;
  final String prompt;
  if(id==3){
   ArrayList<String[]> prior=new ArrayList<>();
   for(int i=Math.max(0,history.length()-3);i<history.length();i++){
    JSONArray prev=history.optJSONArray(i);
    if(prev!=null&&"Lumina".equals(prev.optString(2)))prior.add(new String[]{prev.optString(0),prev.optString(1)});
   }
   try{prompt=Lumina.prompt(q,prior);}catch(IllegalArgumentException ex){toast(ex.getMessage());return;}
  }else prompt=null;
  busy=true;refresh();input.setText("");
  if(history.length()==0)thread.removeAllViews();
  TextView pending=label(q,16,white);bg(pending,0xff2b2b2e);
  LinearLayout.LayoutParams right=new LinearLayout.LayoutParams(-2,-2);right.gravity=Gravity.END;thread.addView(pending,right);
  scroll.post(()->scroll.scrollTo(0,thread.getHeight()));
  exec.execute(()->{
   String a;
   try{
    if(id==3){decoder=null;loaded=-1;a=askLumina(prompt);}
    else if(id==0){closeLumina();a=Guide.reply(q,names[id],rows,nano::answer);}
    else{
     closeLumina();
     a=Guide.reply(q,names[id],rows,k->{
       try{
        if(loaded!=id){loaded=-1;decoder=null;decoder=new Decoder(getAssets().open(id==1?"mini.bin":"core.bin"),id==1?128:256,id==1?5:6);loaded=id;}
        return decoder.answer(k);
       }catch(IOException|RuntimeException e){android.util.Log.w("Cerebra","Model inference unavailable",e);return null;}
      });
    }
   }catch(Exception e){android.util.Log.e("Cerebra","Chat request failed",e);a="Не удалось обработать запрос. Попробуй повторить."; }
   final String answer=a.isEmpty()?"Нет ответа. Попробуй другую формулировку.":a;
   runOnUiThread(()->{
    if(isDestroyed())return;thread.removeView(pending);busy=false;refresh();
    if(history.length()==0)thread.removeAllViews();
    history.put(new JSONArray().put(q).put(answer).put(names[id]));
    if(history.length()>80){history.remove(0);render();}else add(q,answer,names[id]);
    save();
   });
  });
 }
 void link(String path){
  try{startActivity(new android.content.Intent(android.content.Intent.ACTION_VIEW,android.net.Uri.parse(repo+path)));}
  catch(Exception e){Toast.makeText(this,"Нет браузера",Toast.LENGTH_SHORT).show();}
 }
 void knowledge(){
  if(selected==3){luminaSettings();return;}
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
 final ExecutorService network=Executors.newSingleThreadExecutor();
 boolean syncing;
 void update(){
  if(syncing)return;syncing=true;state="Синхронизация Nano…";refresh();
  network.execute(()->{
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
 public void onCreate(Bundle b){
  super.onCreate(b);prefs=getSharedPreferences("private",0);selected=3;prefs.edit().putInt("model",3).apply();
  getWindow().setStatusBarColor(0xff141415);getWindow().setNavigationBarColor(0xff141415);
  icon=getApplicationInfo().icon;
  try{history=new JSONArray(prefs.getString("chat","[]"));}catch(Exception e){history=new JSONArray();}
  try{archive=new JSONArray(prefs.getString("archive","[]"));}catch(Exception e){archive=new JSONArray();}
  root=box(1);root.setPadding(dp(12),dp(4),dp(12),dp(14));root.setBackgroundColor(0xff141415);setContentView(root);
  LinearLayout top=box(0);root.addView(top);
  TextView more=label("☰",18,white);more.setGravity(Gravity.CENTER);more.setContentDescription("Меню");more.setOnClickListener(v->menu());top.addView(more,dp(54),dp(48));
  picker=label("",16,white);picker.setGravity(Gravity.CENTER);
  top.addView(picker,new LinearLayout.LayoutParams(0,-2,1));
  picker.setOnClickListener(v->choose());
  TextView info=label("＋",24,white);info.setContentDescription("Новый чат");info.setOnClickListener(v->switchChat(-1));info.setGravity(Gravity.CENTER);info.setPadding(0,0,0,0);top.addView(info,dp(54),dp(48));
  banner=label("",14,mint);banner.setGravity(Gravity.CENTER);banner.setVisibility(View.GONE);banner.setOnClickListener(v->link("releases/download/android-"+latest+"/Cerebra.apk"));root.addView(banner,-1,-2);
  status=label("",12,gray);status.setPadding(0,0,0,dp(6));status.setGravity(Gravity.CENTER);root.addView(status);
  scroll=new ScrollView(this);thread=box(1);scroll.addView(thread);root.addView(scroll,new LinearLayout.LayoutParams(-1,0,1));
  LinearLayout bottom=box(0);bg(bottom,0xff272729);bottom.setPadding(dp(6),dp(6),dp(6),dp(6));root.addView(bottom);
  input=new EditText(this);input.setHint("Спросить Lumina");input.setTextSize(16);input.setInputType(android.text.InputType.TYPE_CLASS_TEXT|android.text.InputType.TYPE_TEXT_FLAG_MULTI_LINE|android.text.InputType.TYPE_TEXT_FLAG_CAP_SENTENCES);input.setMaxLines(5);input.setBackground(null);input.setPadding(dp(10),dp(8),dp(6),dp(8));input.setFilters(new InputFilter[]{new InputFilter.LengthFilter(400)});
  TextView plus=label("≡",21,gray);plus.setContentDescription("Файлы модели");plus.setOnClickListener(v->luminaSettings());bottom.addView(plus);bottom.addView(input,new LinearLayout.LayoutParams(0,-2,1));go=label("↑",20,0xff102120);go.setGravity(Gravity.CENTER);go.setPadding(0,0,0,0);go.setContentDescription("Отправить");bg(go,white);((GradientDrawable)go.getBackground()).setShape(GradientDrawable.OVAL);bottom.addView(go,dp(44),dp(44));
  go.setOnClickListener(v->send(input.getText().toString()));

  render();refresh();

 }
 protected void onDestroy(){luminaCancel=true;luminaNetwork.shutdownNow();exec.execute(this::closeLumina);exec.shutdown();network.shutdownNow();super.onDestroy();}
}

