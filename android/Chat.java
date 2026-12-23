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
 static final int BUILD=9;
 static final String ACCOUNT_GATEWAY="https://cerebra-accounts-elif.onrender.com";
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
 String historyKey(String base){return accountSession!=null&&accountSession.configured()?base+"_acct_"+prefs.getString("account_scope","unknown"):base;}
 void loadHistory(){try{history=new JSONArray(prefs.getString(historyKey("chat"),"[]"));}catch(Exception e){history=new JSONArray();}try{archive=new JSONArray(prefs.getString(historyKey("archive"),"[]"));}catch(Exception e){archive=new JSONArray();}}
 void save(){
  prefs.edit().putString(historyKey("chat"),history.toString()).putString(historyKey("archive"),archive.toString()).apply();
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
  ScrollView sc=new ScrollView(this);sc.setFillViewport(true);sc.setBackgroundColor(0xff111315);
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
 void choose(){
  Dialog d=sheet(false);LinearLayout l=page(d,false);
  heading(l,"Модель");action(d,l,"Synthesis Lumina · текст",()->{model="lumina";prefs.edit().putString("model",model).apply();refresh();});
  action(d,l,"Synthesis Uria · изображения",()->{model="uria";prefs.edit().putString("model",model).apply();refresh();if(history.length()==0)render();scrollBottom();});
 }
 void menu(){
  Dialog d=sheet(true);LinearLayout list=page(d,true);
  LinearLayout brand=box(0);brand.addView(avatar(44));brand.addView(label("Cerebra AI",21,white));list.addView(brand);
  action(d,list,"＋   Новый чат",()->switchChat(-1));
  heading(list,"Диалоги");
  if(history.length()>0){TextView t=label(history.optJSONArray(0).optString(0),15,white);t.setMaxLines(1);t.setEllipsize(android.text.TextUtils.TruncateAt.END);bg(t,0xff2a3032);list.addView(t,-1,-2);}
  if(archive.length()==0&&history.length()==0)list.addView(label("Пока нет сообщений",14,gray));
  for(int i=archive.length()-1;i>=0;i--){
   final int k=i;action(d,list,archive.optJSONArray(i).optJSONArray(0).optString(0),()->switchChat(k));
  }
  if(history.length()>0)action(d,list,"Удалить текущий чат",()->{
   if(busy)return;
   new AlertDialog.Builder(this).setMessage("Удалить только этот диалог?").setNegativeButton("Отмена",null).setPositiveButton("Удалить",(a,b)->{history=new JSONArray();save();render();}).show();
  });
  heading(list,"Аккаунт"); action(d,list,"Аккаунт Cerebra · лимиты",this::accountPage); if(accountSession.configured())action(d,list,"Удалить сессию с устройства",()->new AlertDialog.Builder(this).setMessage("Серверный токен не будет отозван.").setNegativeButton("Отмена",null).setPositiveButton("Удалить",(x,y)->logout(false)).show());
  heading(list,"Сервис");
  list.addView(label("Lumina и Uria · единый аккаунт Cerebra",14,gray));
  heading(list,"Приложение  ·  "+BUILD);
  action(d,list,latest>BUILD?releaseState:"Проверить обновления",()->checkRelease(true));
  action(d,list,"Все выпуски  ↗",()->link("releases"));
 }
 final ExecutorService exec=Executors.newSingleThreadExecutor();
 LinearLayout root,thread; ScrollView scroll; TextView status;EditText input;
 JSONArray history; SharedPreferences prefs; OwnCredentials server,accountSession,uriaServer; String model="lumina"; String accountRole="",accountName="";
 int dp(int a){return Math.round(a*getResources().getDisplayMetrics().density);}
 LinearLayout box(int direction){
  LinearLayout b=new LinearLayout(this);b.setOrientation(direction);b.setGravity(Gravity.CENTER_VERTICAL);return b;
 }
 TextView label(String s,int size,int color){
  TextView t=new TextView(this);t.setText(s);t.setTextSize(size);t.setTextColor(color);t.setPadding(dp(10),dp(10),dp(10),dp(10));return t;
 }
 void bg(View v,int c){GradientDrawable g=new GradientDrawable();g.setColor(c);g.setCornerRadius(dp(22));v.setBackground(g);}
 final int mint=0xff82eac9,white=0xffecf1f1,gray=0xff9aa9aa;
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

 EditText authField(String hint,boolean secret){
  EditText e=new EditText(this);e.setHint(hint);e.setSingleLine(true);e.setSaveEnabled(false);
  e.setImportantForAutofill(View.IMPORTANT_FOR_AUTOFILL_NO);
  e.setImeOptions(android.view.inputmethod.EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING);
  e.setInputType(android.text.InputType.TYPE_CLASS_TEXT|(secret?android.text.InputType.TYPE_TEXT_VARIATION_PASSWORD:android.text.InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS));
  e.setFilters(new InputFilter[]{new InputFilter.LengthFilter(150)});return e;
 }
 interface Work {void run()throws Exception;}
 void accountWork(Work work,Runnable success){
  busy=true;refresh();exec.execute(()->{
   String error=null;try{work.run();}catch(AccountApi.Error e){error=e.getMessage();}catch(Exception ignored){error="Не удалось безопасно выполнить запрос аккаунта.";}
   final String failure=error;runOnUiThread(()->{if(isDestroyed())return;busy=false;refresh();if(failure!=null)toast(failure);else success.run();});
  });
 }
 void accountPage(){
  if(busy){toast("Дождись завершения запроса");return;}
  if(accountSession.configured()){loadAccountPage();return;}
  LinearLayout fields=box(1);fields.setPadding(dp(20),dp(10),dp(20),dp(12));
  fields.addView(label("Аккаунт Cerebra",21,white));
  fields.addView(label("Вход в Cerebra AI. Сервер уже настроен. Один аккаунт для Lumina и Uria.",14,gray));
  EditText username=authField("Имя пользователя",false),password=authField("Пароль",true);
  fields.addView(username);fields.addView(password);
  AlertDialog d=new AlertDialog.Builder(this).setTitle("Аккаунт Cerebra").setView(fields).setNegativeButton("Отмена",null).setNeutralButton("Регистрация",null).setPositiveButton("Войти",null).create();
  d.getWindow().addFlags(WindowManager.LayoutParams.FLAG_SECURE);
  d.setOnDismissListener(x->{password.getText().clear();username.getText().clear();});d.show();
  java.util.function.Consumer<Boolean> submit=(register)->{
   String url=ACCOUNT_GATEWAY,u=username.getText().toString().trim(),p=password.getText().toString();
   if(u.isEmpty()||p.isEmpty()){password.setError("Укажи имя и пароль");return;}
   d.dismiss();accountWork(()->{
    AccountApi api=new AccountApi(url);if(register)api.register(u,p);
    JSONObject session=api.login(u,p);String token=session.getString("token");
    JSONObject me=api.me(token);api.limits(token);
    String scope=java.util.UUID.nameUUIDFromBytes((AccountApi.base(url)+":"+me.getString("account_id")).getBytes("UTF-8")).toString();
    if(!prefs.edit().putString("account_scope",scope).putString("account_token_id",session.getString("token_id")).commit())throw new IOException();
    accountSession.save(url,token);
   },()->{loadHistory();render();loadAccountPage();});
  };
  d.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener(v->submit.accept(false));
  d.getButton(AlertDialog.BUTTON_NEUTRAL).setOnClickListener(v->submit.accept(true));
 }
 void loadAccountPage(){
  final JSONObject[] result=new JSONObject[2];
  accountWork(()->{
   OwnCredentials.Credentials c=accountSession.load();AccountApi api=new AccountApi(c.endpoint);
   result[0]=api.me(c.apiToken);result[1]=api.limits(c.apiToken);
  },()->showAccount(result[0],result[1]));
 }
 void showAccount(JSONObject me,JSONObject limits){
  String role=me.optString("role");Dialog d=sheet(false);LinearLayout l=page(d,false);
  TextView title=label("Аккаунт Cerebra",21,white);l.addView(title);
  l.addView(label(me.optString("username")+"  ·  "+(role.equals("owner")?"Владелец":role.equals("admin")?"Администратор":"Пользователь"),17,mint));
  boolean unlimited=limits.optBoolean("unlimited");int sec=limits.optInt("window_seconds");
  heading(l,"Лимиты запросов (сервер)");
  l.addView(label("Использовано: "+limits.optInt("used")+(unlimited?" · Безлимитный режим":" из "+limits.optInt("limit")+"\nОсталось: "+limits.optInt("remaining"))+"\nОкно: "+sec+" сек.",16,white));
  if(role.equals("owner"))action(d,l,unlimited?"Включить мои лимиты":"Отключить только мои лимиты",()->accountWork(()->{
   OwnCredentials.Credentials c=accountSession.load();new AccountApi(c.endpoint).selfLimit(c.apiToken,!unlimited);
  },this::loadAccountPage));
  if(role.equals("owner")||role.equals("admin"))action(d,l,"Управление пользователями",this::adminPage);
  action(d,l,"Обновить статус",this::loadAccountPage);
  action(d,l,"Выйти и отозвать токен",()->logout(true));
  action(d,l,"Удалить сессию только с устройства",()->new AlertDialog.Builder(this).setMessage("Серверный токен не будет отозван, если выбрать этот вариант.").setNegativeButton("Отмена",null).setPositiveButton("Удалить", (x,y)->logout(false)).show());
  l.addView(label("Серверный прототип может только проверить авторизацию; если модель не подключена, приложение не выдумывает результат.",13,gray));
 }
 void adminPage(){
  LinearLayout fields=box(1);fields.setPadding(dp(20),dp(10),dp(20),dp(12));
  fields.addView(label("Управление пользователями. Сервер проверяет твою роль и не позволяет обычному аккаунту изменить чужие лимиты.",14,gray));
  EditText user=authField("Имя пользователя",false),limit=authField("Лимит: 1–600",false);limit.setInputType(android.text.InputType.TYPE_CLASS_NUMBER);
  fields.addView(user);fields.addView(limit);
  AlertDialog d=new AlertDialog.Builder(this).setTitle("Администрирование").setView(fields).setNegativeButton("Отмена",null).setPositiveButton("Установить лимит",null).setNeutralButton("Заблокировать",null).create();d.show();
  d.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener(v->{
   final String name=user.getText().toString().trim();final int value;
   try{value=Integer.parseInt(limit.getText().toString());}catch(Exception e){limit.setError("Нужно число 1–600");return;}
   if(name.isEmpty()||value<1||value>600){limit.setError("Укажи пользователя и лимит 1–600");return;}
   d.dismiss();accountWork(()->{OwnCredentials.Credentials c=accountSession.load();new AccountApi(c.endpoint).setLimit(c.apiToken,name,value);},()->{toast("Сервер подтвердил лимит");loadAccountPage();});
  });
  d.getButton(AlertDialog.BUTTON_NEUTRAL).setOnClickListener(v->{
   final String name=user.getText().toString().trim();if(name.isEmpty()){user.setError("Укажи пользователя");return;}d.dismiss();
   new AlertDialog.Builder(this).setTitle("Заблокировать аккаунт?").setMessage("Все токены аккаунта "+name+" будут отозваны сервером.").setNegativeButton("Отмена",null).setPositiveButton("Заблокировать",(x,y)->accountWork(()->{OwnCredentials.Credentials c=accountSession.load();new AccountApi(c.endpoint).block(c.apiToken,name);},()->{toast("Сервер подтвердил блокировку");loadAccountPage();})).show();
  });
 }
 void logout(boolean revoke){
  accountWork(()->{
   if(revoke){OwnCredentials.Credentials c=accountSession.load();new AccountApi(c.endpoint).revoke(c.apiToken,prefs.getString("account_token_id",""));}
   accountSession.clear();prefs.edit().remove("account_scope").remove("account_token_id").apply();
  },()->{loadHistory();render();toast("Сессия удалена");});
 }
 void uriaSettings(){
  if(busy)return;
  LinearLayout fields=box(1);fields.setPadding(dp(18),dp(10),dp(18),dp(12));
  fields.addView(label("Самостоятельный сервер Uria. Только старый режим без аккаунта. Ключ Lumina сюда не передаётся.",14,gray));
  EditText e=authField("https://сервер-uria.onrender.com",false),t=authField("Отдельный ключ Uria",true);
  fields.addView(e);fields.addView(t);
  AlertDialog d=new AlertDialog.Builder(this).setTitle("Подключение Uria").setView(fields).setNegativeButton("Отмена",null).setPositiveButton("Сохранить",null).create();
  d.getWindow().addFlags(WindowManager.LayoutParams.FLAG_SECURE);d.setOnDismissListener(x->t.getText().clear());d.show();
  d.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener(v->{
   final String url=e.getText().toString().trim(),key=t.getText().toString().trim();
   if(!OwnCredentials.validEndpoint(url)||!OwnCredentials.validToken(key)){t.setError("Проверь адрес и ключ");return;}
   d.dismiss();accountWork(()->uriaServer.save(url,key),()->toast("Подключение сохранено"));
  });
 }
 void scrollBottom(){
  scroll.post(()->{scroll.fullScroll(View.FOCUS_DOWN);scroll.scrollTo(0,thread.getHeight());});
 }
 void sendUria(String q){
  if(!accountSession.configured()){accountPage();return;}
  if(UriaClient.prompt(q)==null){input.setError("Пока только цвет, фигура и положение. Пример: красный круг слева.");toast("Uria пока поддерживает простые цветные фигуры 32×32.");return;}
  ((android.view.inputmethod.InputMethodManager)getSystemService(INPUT_METHOD_SERVICE)).hideSoftInputFromWindow(input.getWindowToken(),0);
  busy=true;refresh();if(history.length()==0)thread.removeAllViews();
  LinearLayout pending=box(1);TextView qv=label(q,16,white);bg(qv,0xff23272a);pending.addView(qv);
  LinearLayout line=box(0);ProgressBar spin=new ProgressBar(this,null,android.R.attr.progressBarStyleSmall);line.addView(spin,dp(28),dp(28));line.addView(label("Uria · генерирую… (обычно до минуты)",14,mint));pending.addView(line);thread.addView(pending);scrollBottom();
  exec.execute(()->{
   byte[] png=null;String error=null;
   try{OwnCredentials.Credentials c=accountSession.load();if(!ACCOUNT_GATEWAY.equals(c.endpoint))throw new IOException();png=UriaClient.generate(c.endpoint,c.apiToken,q);}
   catch(AccountApi.Error e){error=e.getMessage();}
   catch(java.net.SocketTimeoutException e){error="Uria не успела сгенерировать изображение. Повтори попытку.";}
   catch(Exception e){error="Не удалось получить изображение. Проверь интернет или повтори запрос.";}
   final byte[] result=png;final String failure=error;
   runOnUiThread(()->{
    if(isDestroyed())return;busy=false;thread.removeView(pending);refresh();
    if(failure!=null){TextView fail=label("Uria · "+failure+"   Повторить ↻",15,0xffffb4a9);fail.setOnClickListener(v->{thread.removeView(fail);sendUria(q);});thread.addView(fail);scrollBottom();return;}
    android.graphics.Bitmap image=android.graphics.BitmapFactory.decodeByteArray(result,0,result.length);
    if(image==null||image.getWidth()!=32||image.getHeight()!=32){thread.addView(label("Uria · сервер прислал непроверенное изображение.",15,0xffffb4a9));scrollBottom();return;}
    history.put(new JSONArray().put(q).put(android.util.Base64.encodeToString(result,android.util.Base64.NO_WRAP)).put("Uria").put("uria-image"));
    if(history.length()>80)history.remove(0);input.setText("");save();render();scrollBottom();
   });
  });
 }
 void addUria(JSONArray row){
  TextView title=label(row.optString(0),16,white);bg(title,0xff23272a);thread.addView(title);
  thread.addView(label("Synthesis Uria · 32×32",13,mint));
  try{
   byte[] png=android.util.Base64.decode(row.optString(1),android.util.Base64.NO_WRAP);
   if(png.length>131072)throw new IOException();
   android.graphics.Bitmap bmp=android.graphics.BitmapFactory.decodeByteArray(png,0,png.length);
   if(bmp==null||bmp.getWidth()!=32||bmp.getHeight()!=32)throw new IOException();
   ImageView iv=new ImageView(this);iv.setImageBitmap(bmp);iv.setScaleType(ImageView.ScaleType.FIT_CENTER);iv.setContentDescription("Изображение Uria: "+row.optString(0));
   if(iv.getDrawable() instanceof android.graphics.drawable.BitmapDrawable)((android.graphics.drawable.BitmapDrawable)iv.getDrawable()).setFilterBitmap(false);
   LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(dp(240),dp(240));lp.gravity=Gravity.CENTER_HORIZONTAL;lp.bottomMargin=dp(12);thread.addView(iv,lp);
  }catch(Exception ignored){thread.addView(label("Не удалось открыть сохранённое изображение Uria.",14,0xffffb4a9));}
 }

 int icon;
 ImageView avatar(int size){
  ImageView i=new ImageView(this);i.setImageResource(icon);
  i.setLayoutParams(new LinearLayout.LayoutParams(dp(size),dp(size)));
  return i;
 }
 void add(String q,String a,String name){
  TextView u=label(q,16,white);u.setPadding(dp(16),dp(11),dp(16),dp(11));bg(u,0xff23272a);u.setMaxWidth((int)(getResources().getDisplayMetrics().widthPixels*.8));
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

   for(String q:(model.equals("uria")?new String[]{"Красный круг слева","Синий квадрат по центру","Зелёный треугольник справа"}:new String[]{"Какие темы ты знаешь?","Что такое Unity?","Расскажи про гравитацию"})){
    TextView t=label(q,15,0xffdedee0);t.setPadding(dp(16),dp(12),dp(16),dp(12));bg(t,0xff222224);
    LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(-2,-2);lp.topMargin=dp(9);empty.addView(t,lp);
    t.setOnClickListener(v->send(q));
   }
  }
  for(int i=0;i<history.length();i++){JSONArray p=history.optJSONArray(i);if(p!=null){if("uria-image".equals(p.optString(3)))addUria(p);else add(p.optString(0),p.optString(1),p.optString(2));}}
 }
 void refresh(){
  picker.setText("Cerebra  "+(model.equals("uria")?"Uria":"Lumina")+" ▾");picker.setEnabled(!busy);
  status.setVisibility(View.VISIBLE);status.setText(busy?(model.equals("uria")?"Uria · генерирую изображение…":"Lumina · обрабатываю…"):accountSession.configured()?(model.equals("uria")?"Uria · 32×32 · цвет, фигура, положение":"Lumina · аккаунт Cerebra"):"Войди или зарегистрируйся"); input.setHint(model.equals("uria")?"Например: красный круг слева":"Спросить Lumina");
  go.setEnabled(!busy);go.setAlpha(busy?.45f:1f);
 }
 void send(String raw){
  String q=raw.trim();if(busy||q.isEmpty())return;
  if(!accountSession.configured()){accountPage();return;} if(model.equals("uria")){sendUria(q);return;}
  ArrayList<String[]> prior=new ArrayList<>();
  // Older on-device Lumina chats and errors are deliberately not transmitted.
  for(int i=Math.max(0,history.length()-3);i<history.length();i++){
   JSONArray prev=history.optJSONArray(i);
   if(prev!=null&&"own-render".equals(prev.optString(3)))prior.add(new String[]{prev.optString(0),prev.optString(1),prev.optString(4)});
  }
  busy=true;refresh();input.setText("");
  if(history.length()==0)thread.removeAllViews();
  TextView pending=label(q,16,white);bg(pending,0xff23272a);
  LinearLayout.LayoutParams right=new LinearLayout.LayoutParams(-2,-2);right.gravity=Gravity.END;thread.addView(pending,right);
  scroll.post(()->scroll.scrollTo(0,thread.getHeight()));
  exec.execute(()->{
   String a=null,error=null,connection=null;
   OwnCredentials.Credentials credential=null;
   try{credential=accountSession.load();if(!ACCOUNT_GATEWAY.equals(credential.endpoint))throw new IOException();}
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
  super.onCreate(b);prefs=getSharedPreferences("private",0);server=new OwnCredentials(this);accountSession=new OwnCredentials(this,"account");uriaServer=new OwnCredentials(this,"uria");model="uria".equals(prefs.getString("model","lumina"))?"uria":"lumina";
  getWindow().setStatusBarColor(0xff16181b);getWindow().setNavigationBarColor(0xff16181b);
  icon=getApplicationInfo().icon;
  loadHistory();
  root=box(1);root.setPadding(dp(12),dp(4),dp(12),dp(14));root.setBackgroundColor(0xff16181b);setContentView(root);
  LinearLayout top=box(0);root.addView(top);
  TextView more=label("☰",18,white);more.setGravity(Gravity.CENTER);more.setContentDescription("Меню");more.setOnClickListener(v->menu());top.addView(more,dp(54),dp(48));
  picker=label("",16,white);picker.setGravity(Gravity.CENTER);
  top.addView(picker,new LinearLayout.LayoutParams(0,-2,1));
  picker.setOnClickListener(v->choose());
  TextView info=label("＋",24,white);info.setContentDescription("Новый чат");info.setOnClickListener(v->switchChat(-1));info.setGravity(Gravity.CENTER);info.setPadding(0,0,0,0);top.addView(info,dp(54),dp(48));
  banner=label("",14,mint);banner.setGravity(Gravity.CENTER);banner.setVisibility(View.GONE);banner.setOnClickListener(v->link("releases/download/android-"+latest+"/Cerebra.apk"));root.addView(banner,-1,-2);
  status=label("",12,gray);status.setPadding(0,0,0,dp(6));status.setGravity(Gravity.CENTER);root.addView(status);
  scroll=new ScrollView(this);thread=box(1);scroll.addView(thread);root.addView(scroll,new LinearLayout.LayoutParams(-1,0,1));
  LinearLayout bottom=box(0);bg(bottom,0xff23272a);bottom.setPadding(dp(6),dp(6),dp(6),dp(6));root.addView(bottom);
  input=new EditText(this);input.setHint("Спросить Lumina");input.setTextSize(16);input.setInputType(android.text.InputType.TYPE_CLASS_TEXT|android.text.InputType.TYPE_TEXT_FLAG_MULTI_LINE|android.text.InputType.TYPE_TEXT_FLAG_CAP_SENTENCES);input.setMaxLines(5);input.setBackground(null);input.setPadding(dp(10),dp(8),dp(6),dp(8));input.setFilters(new InputFilter[]{new InputFilter.LengthFilter(400)});
  TextView plus=label("≡",21,gray);plus.setContentDescription("Подключение сервера Lumina");plus.setOnClickListener(v->accountPage());bottom.addView(plus);bottom.addView(input,new LinearLayout.LayoutParams(0,-2,1));go=label("↑",20,0xff102120);go.setGravity(Gravity.CENTER);go.setPadding(0,0,0,0);go.setContentDescription("Отправить");bg(go,white);((GradientDrawable)go.getBackground()).setShape(GradientDrawable.OVAL);bottom.addView(go,dp(44),dp(44));
  go.setOnClickListener(v->send(input.getText().toString()));

  render();refresh();

 }
 protected void onDestroy(){exec.shutdownNow();super.onDestroy();}
}



