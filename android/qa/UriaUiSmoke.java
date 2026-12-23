package dev.egor.cerebra;
import android.app.*;
import android.content.*;
import android.os.*;
import android.graphics.*;
import android.view.*;
import android.widget.*;
import java.io.*;
import org.json.*;
public final class UriaUiSmoke extends Instrumentation {
 static void require(boolean b,String m){if(!b)throw new AssertionError(m);}
 @Override public void onCreate(Bundle args){super.onCreate(args);start();}
 @Override public void onStart(){
  Bundle out=new Bundle();
  try{
   Intent intent=new Intent(getTargetContext(),Chat.class);intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
   Chat app=(Chat)startActivitySync(intent);waitForIdleSync();
   final boolean[] success={false};
   runOnMainSync(()->{
    try{
     app.model="uria";app.refresh();require(app.picker.getText().toString().contains("Uria"),"model indicator");require(app.input.getHint().toString().contains("красный круг слева"),"hint");
     Bitmap b=Bitmap.createBitmap(32,32,Bitmap.Config.ARGB_8888);Canvas c=new Canvas(b);c.drawColor(Color.WHITE);Paint p=new Paint();p.setColor(Color.RED);c.drawCircle(9,16,6,p);
     ByteArrayOutputStream buf=new ByteArrayOutputStream();b.compress(Bitmap.CompressFormat.PNG,100,buf);byte[] bytes=buf.toByteArray();require(UriaClient.validPng(bytes),"PNG production parser");
     app.history=new JSONArray();app.history.put(new JSONArray().put("красный круг слева — тестовая картинка").put(android.util.Base64.encodeToString(bytes,android.util.Base64.NO_WRAP)).put("Uria").put("uria-image"));
     app.save();app.render();app.scrollBottom();require(findImage(app.thread),"inline image view missing");
     app.loadHistory();app.render();app.scrollBottom();require(findImage(app.thread),"saved image missing after reload");
     success[0]=true;
    }catch(Exception e){throw new RuntimeException(e);}
   });waitForIdleSync();require(success[0],"test main");
   // Wait for actual layout/frame, then draw the native Android view tree and verify visible fixture pixels.
   android.os.SystemClock.sleep(1800);waitForIdleSync();
   final Bitmap[] nativeDrawing={null};
   runOnMainSync(()->{
    int w=app.root.getWidth(),h=app.root.getHeight();require(w>200&&h>200,"root layout incomplete");
    Bitmap rendered=Bitmap.createBitmap(w,h,Bitmap.Config.ARGB_8888);app.root.draw(new Canvas(rendered));nativeDrawing[0]=rendered;
   });
   Bitmap screen=nativeDrawing[0];int[] px=new int[screen.getWidth()*screen.getHeight()];screen.getPixels(px,0,screen.getWidth(),0,0,screen.getWidth(),screen.getHeight());
   int red=0;for(int p:px)if(Color.red(p)>220&&Color.green(p)<60&&Color.blue(p)<60)red++;require(red>100,"red fixture not visible in native drawing: "+red);
   File f=new File(getTargetContext().getFilesDir(),"Uria-actual-render-test.png");try(OutputStream outP=new FileOutputStream(f)){screen.compress(Bitmap.CompressFormat.PNG,100,outP);}
   out.putInt("visible_fixture_red_pixels",red);
   out.putString("stream","URIA_UI_ACTUAL_RENDER_PASS: label, hint, PNG, inline ImageView, save/reload, visible fixture pixels in native frame; synthetic fixture only; no model inference");
   finish(Activity.RESULT_OK,out);
  }catch(Throwable e){out.putString("stream","URIA_UI_FAIL: "+e);finish(Activity.RESULT_CANCELED,out);}
 }
 static boolean findImage(View view){
  if(view instanceof ImageView){CharSequence d=view.getContentDescription();if(d!=null&&d.toString().startsWith("Изображение Uria:")&&((ImageView)view).getDrawable()!=null)return true;}
  if(view instanceof ViewGroup){ViewGroup g=(ViewGroup)view;for(int i=0;i<g.getChildCount();i++)if(findImage(g.getChildAt(i)))return true;}
  return false;
 }
}