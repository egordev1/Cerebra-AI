import json,urllib.parse,urllib.request,pathlib,re
P=pathlib.Path
seen={x.split('\t')[0].casefold() for x in P('out/data.tsv').read_text().splitlines()}
for title in P('trainer/topics.txt').read_text().splitlines():
    if not title.strip() or title.casefold() in seen: continue
    params=dict(action='query',format='json',formatversion=2,prop='extracts|info',inprop='url',exintro=1,explaintext=1,titles=title)
    req=urllib.request.Request('https://ru.wikipedia.org/w/api.php?'+urllib.parse.urlencode(params),headers={'User-Agent':'CerebraStudy/0.2 (https://github.com/egordev1/Cerebra-AI)'})
    with urllib.request.urlopen(req,timeout=20) as f:
        page=json.load(f)['query']['pages'][0]
    intro=' '.join(page.get('extract','').split())
    answer=re.split(r'(?<=[.!?])\s+',intro)[0]
    if not 5<=len(answer.split())<=48 or 'значения' in answer or answer[-1] not in '.!?': continue
    P('incoming.tsv').write_text(title+'\t'+answer+'\n')
    with open('sources.txt','a') as f:
        print(title,page['fullurl'],'Авторы Википедии, CC BY-SA 4.0 https://creativecommons.org/licenses/by-sa/4.0/',file=f)
    break
