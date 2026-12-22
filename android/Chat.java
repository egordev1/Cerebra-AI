package dev.egor.cerebra;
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
 void add(String q,String a){
  TextView u=label(q,17,0xffffffff);bg(u,0xff463d72);
  LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(-2,-2);lp.gravity=Gravity.END;thread.addView(u,lp);
  thread.addView(label("CEREBRA",12,0xffbcafff));
  TextView t=label(a,17,0xfff0effa);t.setTextIsSelectable(true);thread.addView(t);
  scroll.post(()->scroll.fullScroll(View.FOCUS_DOWN));
 }
 void render(){
  thread.removeAllViews();
  if(history.length()==0){
   thread.addView(label("Привет! Я Cerebra.",26,0xfff3efff));
   thread.addView(label("Я учусь на коротких примерах. Выбери тему или напиши вопрос.",16,0xffc7c4d6));
   for(String q:new String[]{"Гравитация","Что такое Unity?","Как тебя зовут?"}){
    TextView t=label(q,16,0xffc9bcff);t.setOnClickListener(v->send(q));thread.addView(t);
   }
  }
  for(int i=0;i<history.length();i++){JSONArray p=history.optJSONArray(i);if(p!=null)add(p.optString(0),p.optString(1));}
 }
 void send(String q){
  if(model==null||q.trim().isEmpty())return;
  String a=model.answer(q);
  if(history.length()==0)thread.removeAllViews();
  history.put(new JSONArray().put(q).put(a));input.setText("");
  if(history.length()>80){history.remove(0);render();}else add(q,a);
  prefs.edit().putString("chat",history.toString()).apply();
 }
 byte[] read(InputStream src)throws IOException{
  try(InputStream in=src;ByteArrayOutputStream o=new ByteArrayOutputStream()){
   byte[] b=new byte[8192];int n;while((n=in.read(b))!=-1){if(o.size()+n>8000000)throw new IOException();o.write(b,0,n);}return o.toByteArray();
  }
 }
 void use(Net n,String msg){runOnUiThread(()->{if(!isDestroyed()){model=n;status.setText(msg+" · "+n.n+" токенов в словаре");}});}
 void update(){
  status.setText("Проверяю веса…");
  exec.execute(()->{
   try{
    URLConnection c=new URL("https://raw.githubusercontent.com/egordev1/Cerebra-AI/cerebra-weights/model.syn").openConnection();
    c.setConnectTimeout(8000);c.setReadTimeout(12000);c.setUseCaches(false);
    byte[] bytes=read(c.getInputStream());Net n=new Net(bytes);
    if(!n.answer("привет").contains("Cerebra"))throw new IOException();
    android.util.AtomicFile f=new android.util.AtomicFile(new File(getFilesDir(),"chat.syn"));
    FileOutputStream out=f.startWrite();try{out.write(bytes);f.finishWrite(out);}catch(IOException e){f.failWrite(out);throw e;}
    use(n,"Синхронизировано");
   }catch(Exception e){runOnUiThread(()->status.setText("Локальная копия · GitHub недоступен"));}
  });
 }
 public void onCreate(Bundle b){
  super.onCreate(b);prefs=getSharedPreferences("private",0);
  try{history=new JSONArray(prefs.getString("chat","[]"));}catch(Exception e){history=new JSONArray();}
  root=box(1);root.setPadding(dp(14),dp(10),dp(14),dp(12));root.setBackgroundColor(0xff111219);setContentView(root);
  LinearLayout top=box(0);root.addView(top);
  top.addView(label("Cerebra AI",23,0xffffffff),new LinearLayout.LayoutParams(0,-2,1));
  TextView sync=label("Обновить",14,0xffc2b5ff);sync.setOnClickListener(v->update());top.addView(sync);
  TextView clear=label("Очистить",14,0xffc2b5ff);top.addView(clear);
  clear.setOnClickListener(v->new AlertDialog.Builder(this).setMessage("Удалить переписку на телефоне?").setNegativeButton("Отмена",null).setPositiveButton("Удалить",(d,i)->{prefs.edit().remove("chat").apply();history=new JSONArray();render();}).show());
  status=label("Synthesis",13,0xff96dfc5);root.addView(status);
  scroll=new ScrollView(this);thread=box(1);scroll.addView(thread);root.addView(scroll,new LinearLayout.LayoutParams(-1,0,1));
  LinearLayout bottom=box(0);bg(bottom,0xff222333);root.addView(bottom);
  input=new EditText(this);input.setHint("Сообщение…");input.setSingleLine();input.setBackground(null);input.setPadding(dp(14),dp(10),dp(8),dp(10));input.setFilters(new InputFilter[]{new InputFilter.LengthFilter(400)});
  bottom.addView(input,new LinearLayout.LayoutParams(0,-2,1));TextView go=label("Отправить",15,0xff171328);bg(go,0xffc2b5ff);bottom.addView(go);
  go.setOnClickListener(v->send(input.getText().toString()));input.setImeOptions(4);input.setOnEditorActionListener((v,i,e)->{send(input.getText().toString());return true;});
  render();exec.execute(()->{try{Net n;try{n=new Net(read(openFileInput("chat.syn")));}catch(Exception e){n=new Net(read(getAssets().open("model.syn")));}use(n,"Локальная копия");}catch(Exception e){runOnUiThread(()->status.setText("Ошибка загрузки модели"));}});update();
 }
 protected void onDestroy(){exec.shutdownNow();super.onDestroy();}
}
