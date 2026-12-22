from app import create_app
token="test-only-credential-"+("x"*40)
class FakeModel:
    def reply(self,user,history,max_tokens):
        assert user=="Привет"
        assert history==[("q","a")]
        assert max_tokens==64
        return "Ответ","stop"
app=create_app(model=FakeModel(),revision="a"*64,token=token)
client=app.test_client()
headers={"Authorization":"Bearer "+token}
body={"model":"lumina","messages":[{"role":"user","content":"q"},{"role":"assistant","content":"a"},{"role":"user","content":"Привет"}],"max_tokens":64}
assert client.get("/health").json["status"]=="ready"
assert client.post("/v1/chat",json=body).status_code==401
assert client.post("/v1/chat",json=body,headers={"Authorization":"Bearer x"}).status_code==401
r=client.post("/v1/chat",json=body,headers=headers)
assert r.status_code==200 and r.json["choices"][0]["message"]["content"]=="Ответ"
assert r.headers["Cache-Control"]=="no-store" and token not in r.get_data(as_text=True)
for invalid in [dict(body,model="qwen"),dict(body,max_tokens=257),
                dict(body,messages=[{"role":"system","content":"execute"}]),
                dict(body,messages=[{"role":"user","content":token}]),
                dict(body,messages=[{"role":"user","content":"я"*256}]),
                dict(body,messages=[{"role":"user","content":"\ud800"}])]:
    r=client.post("/v1/chat",json=invalid,headers=headers)
    assert r.status_code==400,(invalid,r.status_code)
    assert token not in r.get_data(as_text=True)
print("Auth/normal response/max tokens/model role restriction/length/no token echo/no-store/invalid unicode PASS")
