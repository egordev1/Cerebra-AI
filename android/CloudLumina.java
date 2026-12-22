package dev.egor.cerebra;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.URL;
import java.net.SocketTimeoutException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import javax.net.ssl.HttpsURLConnection;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

/** Direct Cloudflare Workers AI HTTPS client. Credentials are supplied from the encrypted local store. */
public final class CloudLumina {
    public static final String MODEL="@cf/qwen/qwen3.8-27b";
    static final int MAX_COMPLETION_TOKENS=768;
    static final int MAX_QUERY_BYTES=8000;
    static final int MAX_HISTORY_BYTES=6000;
    static final int MAX_RESPONSE_BYTES=256*1024;
    private static final String SYSTEM="Ты Lumina, облачная модель-помощник приложения Cerebra AI. Отвечай ясно, конкретно и на языке пользователя. Если не уверен, скажи об этом.";
    private CloudLumina(){}

    /** Contains only locally defined safe display text. Never expose a raw transport/API exception. */
    public static final class Failure extends IOException {
        Failure(String message) { super(message); }
    }

    static boolean validAccount(String value) {
        return value != null && value.matches("[0-9a-fA-F]{32}");
    }
    static boolean validToken(String value) {
        return value != null && value.matches("[A-Za-z0-9_.-]{20,512}");
    }
    private static int bytes(String text) {
        return text.getBytes(StandardCharsets.UTF_8).length;
    }
    private static JSONObject message(String role,String content)throws JSONException {
        return new JSONObject().put("role",role).put("content",content);
    }
    private static String redact(String text,String token) {
        return token == null || token.isEmpty()?text:text.replace(token,"[скрыто]");
    }
    static JSONObject payload(String token,String query,List<String[]> previous)throws IOException {
        if(query==null || query.trim().isEmpty())throw new Failure("Введите сообщение.");
        if(query.contains(token))throw new Failure("Не отправляйте API-токен в сообщение. Храните его только в настройках.");
        if(bytes(query)>MAX_QUERY_BYTES)throw new Failure("Сообщение слишком длинное. Сократите его и повторите.");
        try {
            JSONArray messages=new JSONArray().put(message("system",SYSTEM));
            ArrayList<String[]> recent=new ArrayList<>();
            int budget=MAX_HISTORY_BYTES;
            for(int i=previous==null?-1:previous.size()-1;i>=0 && recent.size()<3;i--){
                String[] pair=previous.get(i);
                if(pair==null || pair.length<2 || pair[0]==null || pair[1]==null)continue;
                String user=redact(pair[0],token), assistant=redact(pair[1],token);
                int cost=bytes(user)+bytes(assistant);
                if(cost>budget)break;
                recent.add(0,new String[]{user,assistant});
                budget-=cost;
            }
            for(String[] pair:recent){
                messages.put(message("user",pair[0]));
                messages.put(message("assistant",pair[1]));
            }
            messages.put(message("user",query));
            return new JSONObject().put("model",MODEL).put("messages",messages)
                .put("reasoning_effort","low").put("max_completion_tokens",MAX_COMPLETION_TOKENS)
                .put("store",false).put("stream",false).put("n",1);
        } catch(JSONException e) { throw new Failure("Не удалось подготовить сообщение."); }
    }
    static String response(InputStream stream)throws IOException {
        if(stream==null)return "";
        try(InputStream in=stream; ByteArrayOutputStream out=new ByteArrayOutputStream()){
            byte[] buffer=new byte[4096];
            int n;
            while((n=in.read(buffer))!=-1) {
                if(out.size()+n>MAX_RESPONSE_BYTES)throw new Failure("Сервис прислал слишком большой ответ.");
                out.write(buffer,0,n);
            }
            return new String(out.toByteArray(),StandardCharsets.UTF_8);
        }
    }
    static int errorCode(JSONObject body){
        if(body==null)return -1;
        JSONObject err=body.optJSONObject("error");
        if(err!=null && err.has("code"))return err.optInt("code",-1);
        JSONArray errs=body.optJSONArray("errors");
        if(errs!=null && errs.length()>0){
            JSONObject first=errs.optJSONObject(0);
            if(first!=null)return first.optInt("code",-1);
        }
        return -1;
    }
    static Failure apiError(int status,int code){
        if(code==3036)return new Failure("Бесплатный дневной лимит Cloudflare исчерпан. Он обновится в 00:00 UTC. Платный тариф не подключайте.");
        if(code==3040)return new Failure("Модель временно перегружена. Попробуйте позже.");
        if(code==5035 || status==402)return new Failure("Для этой операции требуется платный тариф. Запрос остановлен.");
        if(status==401 || status==403)return new Failure("Cloudflare отклонил доступ. Проверьте Account ID и разрешение Workers AI: Read у API-токена.");
        if(status==429)return new Failure("Cloudflare ограничил запросы: дневной лимит или временная перегрузка. Попробуйте позже.");
        if(status>=300 && status<400)return new Failure("Cloudflare перенаправил запрос. Переход заблокирован для защиты API-токена.");
        if(status==408 || status==504)return new Failure("Cloudflare не успел ответить. Попробуйте более короткий вопрос.");
        if(status==413)return new Failure("Сообщение слишком длинное.");
        if(status>=500)return new Failure("Cloudflare временно недоступен. Попробуйте позже.");
        return new Failure("Cloudflare отклонил запрос (HTTP "+status+").");
    }
    static String parse(String raw,int status,String token)throws IOException {
        JSONObject body=null;
        try { body=new JSONObject(raw); }catch(JSONException ignored){}
        if(status<200 || status>=300)throw apiError(status,errorCode(body));
        if(body==null)throw new Failure("Сервис вернул некорректный ответ.");
        if(body.has("error") && !body.isNull("error") || body.has("success") && !body.optBoolean("success",true))
            throw apiError(400,errorCode(body));
        try {
            JSONObject data=body.optJSONObject("result");
            if(data==null)data=body;
            JSONObject choice=data.getJSONArray("choices").getJSONObject(0);
            JSONObject message=choice.getJSONObject("message");
            Object content=message.opt("content");
            String text=content instanceof String?((String)content).trim():"";
            if(text.isEmpty())
                throw new Failure("Модель не успела сформировать ответ в пределах лимита. Попробуйте короткий вопрос.");
            return redact(text,token);
        }catch(JSONException e){throw new Failure("Сервис вернул ответ неизвестного формата.");}
    }
    public static String reply(String accountId,String apiToken,String query,List<String[]> previous)throws IOException {
        if(!validAccount(accountId)||!validToken(apiToken))throw new Failure("Проверьте Account ID и API-токен в настройках Lumina.");
        byte[] body=payload(apiToken,query,previous).toString().getBytes(StandardCharsets.UTF_8);
        HttpsURLConnection c=null;
        try {
            // Fixed HTTPS host and validated account path; no configurable URLs or redirects.
            URL url=new URL("https://api.cloudflare.com/client/v4/accounts/"+accountId+"/ai/v1/chat/completions");
            c=(HttpsURLConnection)url.openConnection();
            c.setInstanceFollowRedirects(false);
            c.setUseCaches(false);
            c.setRequestMethod("POST");
            c.setConnectTimeout(15000);
            c.setReadTimeout(75000);
            c.setDoOutput(true);
            c.setRequestProperty("Authorization","Bearer "+apiToken);
            c.setRequestProperty("Content-Type","application/json; charset=utf-8");
            c.setRequestProperty("Accept","application/json");
            c.setFixedLengthStreamingMode(body.length);
            try(OutputStream out=c.getOutputStream()){out.write(body);}
            int status=c.getResponseCode();
            if(status>=300 && status<400)throw apiError(status,-1);
            String raw=response(status>=200 && status<300?c.getInputStream():c.getErrorStream());
            return parse(raw,status,apiToken);
        }catch(Failure e){throw e;}
        catch(SocketTimeoutException e){throw new Failure("Истекло время ожидания Cloudflare. Попробуйте позже.");}
        catch(IOException | RuntimeException e){throw new Failure("Не удалось связаться с Cloudflare. Проверьте подключение к интернету.");}
        finally{if(c!=null)c.disconnect();}
    }
}
