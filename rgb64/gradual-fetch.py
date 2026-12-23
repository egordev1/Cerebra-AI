"""Fetch exactly four already verified licensed sources, fail closed; no retries."""
import hashlib,io,json,urllib.parse,urllib.request
from pathlib import Path
from PIL import Image,ImageOps
BASE=Path(__file__).parent
def sha(x):return hashlib.sha256(x).hexdigest()
class NoRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,*args,**kwargs):raise RuntimeError('redirect forbidden')
rows=json.loads((BASE/'gradual-sources.json').read_text(encoding='utf-8'))['rows']
assert len(rows)==4 and len({r['group'] for r in rows})==4
assert [(r['category'],r['role']) for r in rows]==[('apple','parent'),('apple','new'),('cup','parent'),('cup','new')]
out=BASE/'four-source-cache';out.mkdir(exist_ok=False)
for r in rows:
 assert r['license']=='CC BY 2.0' and r['author'] and r['source_page'] and r['split']=='train'
 u=urllib.parse.urlparse(r['source_url'])
 assert u.scheme=='https' and u.hostname=='live.staticflickr.com' and u.port in (None,443) and not u.username and not u.password
 assert 0<r['source_bytes']<=4*1024*1024
 try:
  req=urllib.request.Request(r['source_url'],headers={'User-Agent':'CerebraAI licensed source verification, one request, no retry'})
  with urllib.request.build_opener(NoRedirect()).open(req,timeout=12) as res: raw=res.read(r['source_bytes']+1)
  assert len(raw)==r['source_bytes'] and sha(raw)==r['source_sha256'],'source length/hash mismatch'
  img=ImageOps.fit(ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert('RGB'),(128,128),Image.Resampling.LANCZOS,centering=(.5,.5))
  buf=io.BytesIO();img.save(buf,format='PNG');png=buf.getvalue()
  assert sha(png)==r['normalized_sha256'],'normalized hash mismatch'
  (out/(r['id']+'.png')).write_bytes(png)
  print('SOURCE_VERIFIED',r['id'],flush=True)
 except Exception as e:
  print('SOURCE_ABORT',r['id'],type(e).__name__,str(e),flush=True);raise
assert len(list(out.glob('*.png')))==4
print('URIA_FOUR_SOURCE_GATE_PASS',flush=True)
