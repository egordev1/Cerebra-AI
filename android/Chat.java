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
 static final int BUILD=7;
 boolean checking;long checked;String releaseState="Проверить обновления";
 int latest=0;TextView banner;
 static int releaseTag(String tag){return tag!=null&&tag.matches("android-[1-9][0-9]{0,8}")?Integer.parseInt(tag.substring(8)):0;}
 int latestCode()throws Exception{
  try{
   HttpURLConnection c=(HttpURLConnection)new URL(repo+"releases/latest").openConnection();
   c.setInstanceFollowRedirects(false);c.setConnectTimeout(5000);c.setReadTimeout(6000);c.setUseCaches(false);
   c.setRequestProperty("User-Agent","CerebraAndroid/0.7");
   int rc=c.getResponseCode();String loc=c.getHeaderField("Location");c.disconnect();
   if(rc>=300&&rc<400&&loc!=null){
    int code=releaseTag(loc.substring(loc.lastIndexOf('/')+1));
    if(code>0)return code;
   }
  }catch(Exception ignored){}
  HttpURLConnection api=(HttpURLConnection)new URL("https://api.github.com/repos/egordev1/Cerebra-AI/releases/latest").openConnection();
  api.setConnectTimeout(5000);api.setReadTimeout(6000);api.setUseCaches(false);api.setRequestProperty("User-Agent","CerebraAndroid/0.7");
  try{
   JSONObject r=new JSONObject(new String(read(api.getInputStream()),"UTF-8"));
   JSONArray files=r.getJSONArray("assets");
   for(int i=0;i<files.length();i++)if(files.getJSONObject(i).getString("name").equals("Cerebra.apk"))return releaseTag(r.getString("tag_name"));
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
  action(d,list,"Подключение сервера Lumina",this::luminaSettings);
  heading(list,"Приложение  ·  "+BUILD);
  action(d,list,latest>BUILD?releaseState:"Проверить обновления",()->checkRelease(true));
  action(d,list,"Все выпуски  ↗",()->link("releases"));
 }
 final ExecutorService exec=Executors.newSingleThreadExecutor();
 LinearLayout root,thread; ScrollView scroll; TextView status;EditText input;
 JSONArray history; SharedPreferences prefs; OwnCredentials server;
 int dp(int a){return Math.round(a*getResources().getDisplayMetrics().density);}
 LinearLayout box(int direction){
  LinearLayout b=new LinearLayout(this);b.setOrientation(direction);b.setGravity(Gravity.CENTER_VERTICAL);return b;
 }
 TextView label(String s,int size,int color){
  TextView t=new TextView(this);t.setText(s);t.setTextSize(size);t.setTextColor(color);t.setPadding(dp(10),dp(10),dp(10),dp(10));return t;
 }
 void bg(View v,int c){GradientDrawable g=new GradientDrawable();g.setColor(c);g.setCornerRadius(dp(22));v.setBackground(g);}
 final int mint=0xff87eed4,white=0xfff0f3f4,gray=0xff9aa7ad;
 final String repo="https://github.com/egordev1/Cerebra-AI/";
 boolean busy;
 TextView picker,go;
 String luminaStatus(){return server.configured()?"Lumina · экспериментальная · сервер настроен":"Lumina · экспериментальная · нужен сервер";}
 void luminaSettings(){
  if(busy){toast("Дождись завершения запроса");return;}
  LinearLayout fields=box(1);fields.setPadding(dp(20),dp(8),dp(20),dp(12));
  TextView info=label("Synthesis Lumina · собственная экспериментальная модель\n\nУкажи адрес своего сервера Render и выданный им отдельный ключ доступа. Ответ формируется на этом сервере, не в сторонней модели. Каждому запросу передаётся текущий вопрос и до трёх последних успешных облачных пар из этого чата, относящихся к тому же подключению. Старые локальные и чужие облачные диалоги не отправляются.\n\nЭто ранний прототип: может не знать ответов и ошибаться. Нужен интернет и работающий сервер. Бесплатный Render может отключаться или долго запускаться.",14,white);
  fields.addView(info);
  EditText account=new EditText(this);account.setHint("https://имя-сервера.onrender.com");account.setSingleLine(true);account.setInputType(android.text.InputType.TYPE_CLASS_TEXT|android.text.InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS);account.setFilters(new InputFilter[]{new InputFilter.LengthFilter(150)});
  EditText token=new EditText(this);token.setHint("Ключ доступа сервера");token.setSingleLine(true);token.setInputType(android.text.InputType.TYPE_CLASS_TEXT|android.text.InputType.TYPE_TEXT_VARIATION_PASSWORD|android.text.InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS);token.setFilters(new InputFilter[]{new InputFilter.LengthFilter(512)});
  for(EditText f:new EditText[]{account,token}){f.setSaveEnabled(false);f.setImportantForAutofill(View.IMPORTANT_FOR_AUTOFILL_NO);f.setImeOptions(android.view.inputmethod.EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING);fields.addView(f);}
  ScrollView sc=new ScrollView(this);sc.addView(fields);
  AlertDialog d=new AlertDialog.Builder(this).setTitle("Настройки Lumina").setView(sc)
   .setNegativeButton("Отмена",null).setNeutralButton("Забыть токен",(dialog,w)->forgetServer())
   .setPositiveButton("Сохранить и подключить",null).create();
  d.getWindow().addFlags(WindowManager.LayoutParams.FLAG_SECURE);
  d.setOnDismissListener(dialog->{account.getText().clear();token.getText().clear();});
  d.show();
  d.getButton(AlertDialog.BUTTON_NEUTRAL).setVisibility(server.configured()?View.VISIBLE:View.GONE);
  d.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener(v->{
   final String a=account.getText().toString().trim(),t=token.getText().toString().trim();
   if(!OwnCredentials.validEndpoint(a)){account.setError("Нужен HTTPS-адрес *.onrender.com");return;}
   if(!OwnCredentials.validToken(t)){token.setError("Проверь ключ доступа (20–512 символов)");return;}
   d.dismiss();busy=true;refresh();
   exec.execute(()->{
    String message;try{server.save(a,t);message="Настройки сохранены. Отправь первый запрос для проверки.";}
    catch(Exception ignored){message="Не удалось безопасно сохранить настройки. Попробуй снова.";}
    final String result=message;
    runOnUiThread(()->{if(isDestroyed())return;busy=false;refresh();toast(result);});
   });
  });
 }
 void forgetServer(){
  if(busy)return;
  new AlertDialog.Builder(this).setTitle("Забыть данные подключения?").setMessage("Токен будет удалён с телефона. Диалоги сохранятся.")
   .setNegativeButton("Отмена",null).setPositiveButton("Удалить",(dialog,w)->{
    busy=true;refresh();exec.execute(()->{
     String message;try{server.clear();message="Данные подключения удалены";}catch(Exception ignored){message="Не удалось полностью очистить настройки. Повтори попытку.";}
     final String result=message;runOnUiThread(()->{if(isDestroyed())return;busy=false;refresh();toast(result);});
    });
   }).show();
 }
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
  status.setVisibility(View.VISIBLE);status.setText(busy?"Обрабатываю…":luminaStatus());
  go.setEnabled(!busy);go.setAlpha(busy?.45f:1f);
 }
 void send(String raw){
  String q=raw.trim();if(busy||q.isEmpty())return;
  if(!server.configured()){luminaSettings();return;}
  ArrayList<String[]> prior=new ArrayList<>();
  // Older on-device Lumina chats and errors are deliberately not transmitted.
  for(int i=Math.max(0,history.length()-3);i<history.length();i++){
   JSONArray prev=history.optJSONArray(i);
   if(prev!=null&&"own-render".equals(prev.optString(3)))prior.add(new String[]{prev.optString(0),prev.optString(1),prev.optString(4)});
  }
  busy=true;refresh();input.setText("");
  if(history.length()==0)thread.removeAllViews();
  TextView pending=label(q,16,white);bg(pending,0xff2b2b2e);
  LinearLayout.LayoutParams right=new LinearLayout.LayoutParams(-2,-2);right.gravity=Gravity.END;thread.addView(pending,right);
  scroll.post(()->scroll.scrollTo(0,thread.getHeight()));
  exec.execute(()->{
   String a=null,error=null,connection=null;
   OwnCredentials.Credentials credential=null;
   try{credential=server.load();}
   catch(Exception ignored){error="Не удалось прочитать подключение. Открой настройки Lumina и введи ключ снова.";}
   if(credential!=null){
    connection=credential.revision;
    ArrayList<String[]> allowed=new ArrayList<>();
    for(String[] pair:prior)if(connection.equals(pair[2]))allowed.add(new String[]{pair[0],pair[1]});
    try{a=OwnLumina.reply(credential.endpoint,credential.apiToken,q,allowed);}
    catch(OwnLumina.Failure failed){error=failed.getMessage();}
    catch(Exception ignored){error="Не удалось получить ответ от сервера Lumina. Проверь интернет и подключение.";}
   }
   if(error==null&&(a==null||a.trim().isEmpty()))error="Сервер не вернул ответ. Попробуй снова.";
   final String answer=a,failure=error,connectionRevision=connection;
   runOnUiThread(()->{
    if(isDestroyed())return;thread.removeView(pending);busy=false;refresh();
    if(failure!=null){input.setText(q);input.setSelection(input.length());render();toast(failure);return;}
    if(history.length()==0)thread.removeAllViews();
    history.put(new JSONArray().put(q).put(answer).put("Lumina").put("own-render").put(connectionRevision));
    if(history.length()>80){history.remove(0);render();}else add(q,answer,"Lumina");
    save();
   });
  });
 }
 void link(String path){
  try{startActivity(new android.content.Intent(android.content.Intent.ACTION_VIEW,android.net.Uri.parse(repo+path)));}
  catch(Exception e){Toast.makeText(this,"Нет браузера",Toast.LENGTH_SHORT).show();}
 }
 byte[] read(InputStream src)throws IOException{
  try(InputStream in=src;ByteArrayOutputStream o=new ByteArrayOutputStream()){
   byte[] b=new byte[8192];int n;while((n=in.read(b))!=-1){if(o.size()+n>8000000)throw new IOException();o.write(b,0,n);}return o.toByteArray();
  }
 }
 public void onCreate(Bundle b){
  super.onCreate(b);prefs=getSharedPreferences("private",0);server=new OwnCredentials(this);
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
  TextView plus=label("≡",21,gray);plus.setContentDescription("Подключение сервера Lumina");plus.setOnClickListener(v->luminaSettings());bottom.addView(plus);bottom.addView(input,new LinearLayout.LayoutParams(0,-2,1));go=label("↑",20,0xff102120);go.setGravity(Gravity.CENTER);go.setPadding(0,0,0,0);go.setContentDescription("Отправить");bg(go,white);((GradientDrawable)go.getBackground()).setShape(GradientDrawable.OVAL);bottom.addView(go,dp(44),dp(44));
  go.setOnClickListener(v->send(input.getText().toString()));

  render();refresh();

 }
 protected void onDestroy(){exec.shutdownNow();super.onDestroy();}
}



