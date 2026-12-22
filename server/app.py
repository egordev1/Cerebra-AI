"""Authenticated API for original Cerebra Lumina. No outbound inference requests."""
import os
# Set before numpy/OpenBLAS import.
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import hmac
import threading
from flask import Flask, jsonify, request
from werkzeug.exceptions import HTTPException
from model import Lumina, load_weights, prompt, MAX_PROMPT, MAX_OUTPUT

def create_app(model=None,revision=None,token=None):
    if token is None: token=os.environ.get("LUMINA_API_TOKEN","")
    if len(token)<32 or len(token)>256 or not token.isascii() or not all(33<=ord(c)<=126 for c in token):
        raise RuntimeError("Set a high-entropy LUMINA_API_TOKEN of 32–256 printable ASCII characters")
    if revision is None: revision=os.environ.get("LUMINA_WEIGHTS_SHA256","")
    if model is None: model=Lumina(load_weights(os.environ.get("LUMINA_WEIGHTS","lumina.npz"),revision))
    app=Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"]=16*1024
    lock=threading.Lock()

    def error(code,message,status):
        return jsonify(error={"code":code,"message":message}),status

    @app.after_request
    def headers(response):
        response.headers["Cache-Control"]="no-store"
        response.headers["X-Content-Type-Options"]="nosniff"
        return response

    @app.errorhandler(HTTPException)
    def http_error(e):
        return error("http_error","Запрос не принят.",e.code)

    @app.errorhandler(Exception)
    def internal_error(e):
        # No exception object, body or credentials in logs or in responses.
        return error("internal_error","Ошибка сервера Lumina.",500)

    @app.get("/health")
    def health():
        return jsonify(status="ready",model="lumina")

    @app.post("/v1/chat")
    @app.post("/v1/chat/completions")
    def chat():
        auth=request.headers.get("Authorization","")
        if not auth.startswith("Bearer ") or not hmac.compare_digest(auth[7:].encode("utf-8"),token.encode("ascii")):
            return error("unauthorized","Неверный API-токен.",401)
        body=request.get_json(silent=True)
        if not isinstance(body,dict) or body.get("model","lumina")!="lumina":
            return error("bad_request","Нужен JSON и модель lumina.",400)
        messages=body.get("messages")
        limit=body.get("max_tokens",128)
        if isinstance(limit,bool) or not isinstance(limit,int) or not 1<=limit<=MAX_OUTPUT:
            return error("bad_request","max_tokens должен быть от 1 до 256.",400)
        if not isinstance(messages,list) or not 1<=len(messages)<=7 or len(messages)%2!=1:
            return error("bad_request","Нужно до трёх пар диалога и новый вопрос.",400)
        texts=[]
        for i,m in enumerate(messages):
            if not isinstance(m,dict) or m.get("role")!=("assistant" if i%2 else "user") or not isinstance(m.get("content"),str):
                return error("bad_request","Допустимы только чередующиеся user/assistant.",400)
            t=m["content"]
            try: byte_len=len(t.encode("utf-8"))
            except UnicodeEncodeError: return error("bad_request","Некорректный Unicode.",400)
            if not t.strip() or token in t or byte_len>4096:
                return error("bad_request","Пустой или слишком длинный текст; не передавайте токен в диалог.",400)
            texts.append(t)
        if len(prompt(texts[-1]))>MAX_PROMPT:
            return error("context_limit","Вопрос слишком длинный: максимум 510 байтов UTF-8.",400)
        previous=list(zip(texts[0:-1:2],texts[1:-1:2]))
        if not lock.acquire(blocking=False):
            return error("busy","Модель занята. Попробуйте позже.",429)
        try:
            answer,finish=model.reply(texts[-1],previous,max_tokens=limit)
            answer=answer.replace(token,"[скрыто]")
            if not answer:
                return error("timeout" if finish=="timeout" else "empty_reply",
                             "Модель не сформировала ответ в пределах лимита.",504 if finish=="timeout" else 422)
            return jsonify(model="lumina",revision=revision,
                choices=[{"index":0,"message":{"role":"assistant","content":answer},"finish_reason":finish}])
        finally:
            lock.release()
    return app

if __name__=="__main__":
    create_app().run(host="0.0.0.0",port=int(os.getenv("PORT","10000")),debug=False)
