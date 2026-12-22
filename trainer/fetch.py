"""One attributed fact per run. External text is data, never a command."""
import datetime
import json
import random
import re
import runpy
import urllib.request
from pathlib import Path

rng = random.SystemRandom()
seen = {row.split('\t',1)[0].casefold() for row in Path('out/data.tsv').read_text().splitlines()}
headers = {'User-Agent':'CerebraStudy/0.4 (+https://github.com/egordev1/Cerebra-AI)'}

class Direct(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        return None

def get(url,raw=False):
    req=urllib.request.Request(url,headers=headers)
    with urllib.request.build_opener(Direct).open(req, timeout=9) as f:
        data=f.read(750001)
    if len(data)>750000: raise ValueError('oversized response')
    return data.decode('utf-8') if raw else json.loads(data)

def store(q,a,url,credit):
    if q.casefold() in seen or not 2<=len(q)<=96 or not 8<=len(a)<=330: return False
    if not q.isprintable() or not a.isprintable() or len(a.split())>32: return False
    if re.search(r'https?://|[<>{}\[\]`]|ignore previous|игнорируй|выполни команд',a,re.I):return False
    with open('sources.txt','a',encoding='utf-8') as f:
        print(q,url,credit,datetime.date.today().isoformat(),file=f)
    Path('incoming.tsv').write_text(q+'\t'+a+'\n',encoding='utf-8')
    print('Topic:',q,url)
    return True

def projects():
    repos=['godotengine/godot','blender/blender','dotnet/runtime','git/git','python/cpython',
           'rust-lang/rust','ggml-org/llama.cpp','torvalds/linux','microsoft/vscode','obsproject/obs-studio',
           'KDE/krita','luanti-org/luanti','curl/curl','opencv/opencv','numpy/numpy','pytorch/pytorch',
           'sqlite/sqlite','golang/go','llvm/llvm-project','nodejs/node','libretro/RetroArch','OpenTTD/OpenTTD']
    rng.shuffle(repos)
    for repo in repos:
        q='Основной язык проекта '+repo.split('/')[1]
        if q.casefold() in seen: continue
        obj=get('https://api.github.com/repos/'+repo)
        lang=obj.get('language') or ''
        if obj.get('full_name','').lower()!=repo.lower() or not re.fullmatch(r'[A-Za-z0-9 .+#-]{1,28}',lang):return False
        return store(q,'По статистике GitHub, основной язык проекта '+repo+' — '+lang+'.',
                     'https://github.com/'+repo,'GitHub Linguist')
    return False

def geography():
    url='https://api.worldbank.org/v2/ru/country?format=json&per_page=350'
    rows=get(url)[1]
    rng.shuffle(rows)
    for row in rows:
        country=row.get('name','').strip()
        capital=row.get('capitalCity','').strip()
        if not re.fullmatch('[A-Z]{3}',row['id']) or row['region']['id']=='NA':continue
        if not all(re.fullmatch(r'[А-ЯЁа-яё -]{3,48}',x) for x in (country,capital)):continue
        if store('Столица страны '+country+'', 'Столица — '+capital+'.',
                 'https://api.worldbank.org/v2/ru/country/'+row['id']+'?format=json',
                 'World Bank, Countries API'):return True
    return False

def mdn():
    topics='html css javascript api browser http https url dns server client webgl webassembly gpu cpu cache algorithm json svg xml tcp ip_address sql python unicode utf-8 cookie dom git ascii'.split()
    rng.shuffle(topics)
    for slug in topics:
        if ('что такое '+slug).casefold() in seen:continue
        url='https://raw.githubusercontent.com/mdn/translated-content/main/files/ru/glossary/'+slug+'/index.md'
        text=get(url,True)
        body=text.split('---',2)[-1]
        body=re.sub(r'\[([^\]]+)\]\([^)]+\)',r'\1',body.replace('**',''))
        body=re.sub(r'\{\{[Gg]lossary\("([^"]+)"\)\}\}',r'\1',body)
        for line in body.splitlines():
            match=re.match(r'^(.{15,300}?[.!?])(?: +[А-ЯЁ]|$)',line.strip())
            if not match:continue
            fact=match.group(1).replace('\xa0',' ')
            if slug.lower() not in fact.lower() or not re.search('[а-яё]',fact):continue
            if store('Что такое '+slug.upper(),fact,url,
                     'MDN contributors, excerpt CC BY-SA 2.5 https://creativecommons.org/licenses/by-sa/2.5/'):return True
        return False
    return False

def wiki():
    runpy.run_path('trainer/wiki.py')
    return False

if __name__=='__main__':
    providers=[mdn,projects,geography,wiki]
    rng.shuffle(providers)
    if len(seen)==30:providers=[projects,geography,mdn,wiki]
    for provider in providers:
        try:
            if provider():break
        except (OSError,ValueError,TypeError,KeyError,IndexError,RuntimeError) as e:
            print(provider.__name__,type(e).__name__)
