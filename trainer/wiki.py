import json, urllib.parse, urllib.request, pathlib, re, random
P = pathlib.Path
seen = {x.split('\t')[0].casefold() for x in P('out/data.tsv').read_text().splitlines()}
seeds = P('trainer/topics.txt').read_text().splitlines()
rng = random.SystemRandom()
rng.shuffle(seeds)
headers = {'User-Agent':'CerebraStudy/0.3 (https://github.com/egordev1/Cerebra-AI)'}
def query(**kwargs):
    params = dict(action='query',format='json',formatversion=2, **kwargs)
    req = urllib.request.Request('https://ru.wikipedia.org/w/api.php?'+urllib.parse.urlencode(params),headers=headers)
    with urllib.request.urlopen(req,timeout=18) as f:
        result = json.load(f)
    if 'error' in result: raise RuntimeError(result['error'])
    return result.get('query',{}).get('pages',[])
def eligible(t):
    return t.casefold() not in seen and re.fullmatch(r'[А-ЯЁа-яё -]{3,55}',t)
topics = [s for s in seeds if eligible(s)]
if len(topics)<8 or rng.randrange(3)==0:
    for page in query(titles='|'.join(seeds[:3]),prop='links',plnamespace=0,pllimit=200):
        topics.extend(item['title'] for item in page.get('links',[]) if eligible(item['title']))
topics=list(dict.fromkeys(topics))
rng.shuffle(topics)
for i in (0,10):
    batch=topics[i:i+10]
    if not batch: break
    pages=query(titles='|'.join(batch),prop='extracts|info',inprop='url',exintro=1,explaintext=1,exlimit=10,exchars=650)
    rng.shuffle(pages)
    for page in pages:
        title=page['title']
        intro=' '.join(page.get('extract','').split())
        if not eligible(title) or 'значения' in intro[:150]: continue
        match=re.match(r'(.{20,330}?[.!?])(?: +[А-ЯЁ]|$)', intro)
        if not match: continue
        answer=match.group(1)
        if not 5<=len(answer.split())<=32 or answer.count('(')!=answer.count(')'): continue
        if not any(d in answer for d in [' — ',' – ',' - ']): continue
        P('incoming.tsv').write_text(title+'\t'+answer+'\n')
        with open('sources.txt','a') as f:
            print(title,page['fullurl'],'Авторы Википедии, CC BY-SA 4.0 https://creativecommons.org/licenses/by-sa/4.0/',file=f)
        print('Topic:',title)
        raise SystemExit(0)
