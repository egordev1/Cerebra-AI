"""Public train-only exact source fetch. Fail closed: no retries, arbitrary domains, or audit rows."""
import argparse,hashlib,io,json,re,urllib.parse,urllib.request,concurrent.futures,threading
from pathlib import Path
from PIL import Image,ImageOps
ALLOW_LICENSES={'Public domain','CC0','CC0 1.0','CC BY 2.0','CC BY 2.5','CC BY 3.0','CC BY 4.0'}
ALLOW_HOSTS={'live.staticflickr.com','www.fws.gov','npgallery.nps.gov','www.nps.gov','images.metmuseum.org','collectionapi.metmuseum.org'}
MAX_BYTES=4*1024*1024
MAX_TOTAL=200*1024*1024
STOP=threading.Event()
def digest(b):return hashlib.sha256(b).hexdigest()
class SafeRedirect(urllib.request.HTTPRedirectHandler):
 def __init__(self,hosts):super().__init__();self.hosts=set(hosts)
 def redirect_request(self,req,fp,code,msg,headers,newurl):
  u=urllib.parse.urlparse(newurl)
  if u.scheme!='https' or u.hostname not in self.hosts or u.username or u.password or u.port not in (None,443):raise RuntimeError('unapproved redirect')
  return urllib.request.Request(newurl,headers=dict(req.header_items()),method=req.get_method())
def main():
 a=argparse.ArgumentParser();a.add_argument('--manifest',required=True);a.add_argument('--out',required=True);args=a.parse_args();rows=json.load(open(args.manifest))['rows'];out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
 assert len(rows)>=48 and len({r['group'] for r in rows})>=24
 assert all(r['split']=='train' for r in rows)
 assert len({r['id'] for r in rows})==len(rows) and len({r['source_sha256'] for r in rows})==len(rows)
 assert 48<=len(rows)<=64 and sum(r['source_bytes'] for r in rows)<=MAX_TOTAL
 for r in rows:
  assert re.fullmatch(r'[A-Za-z0-9_-]{1,70}',r['id']) and r['license'] in ALLOW_LICENSES and r['author'] and r['source_page']
  assert re.fullmatch(r'[a-f0-9]{64}',r['source_sha256']) and re.fullmatch(r'[a-f0-9]{64}',r['normalized_sha256'])
  assert isinstance(r['source_bytes'],int) and 1<=r['source_bytes']<=MAX_BYTES
  u=urllib.parse.urlparse(r['source_url']);hosts=set(r['allowed_hosts'])
  assert hosts and hosts<=ALLOW_HOSTS and u.hostname in hosts and u.scheme=='https' and u.port in (None,443) and not u.username and not u.password
 def one(r):
  if STOP.is_set():raise RuntimeError('preflight stopped')
  try:
   req=urllib.request.Request(r['source_url'],headers={'User-Agent':'CerebraAI public licensed research (one exact source request; no retry)'})
   with urllib.request.build_opener(SafeRedirect(r['allowed_hosts'])).open(req,timeout=12) as res:
    raw=res.read(r['source_bytes']+1);assert len(raw)==r['source_bytes'] and digest(raw)==r['source_sha256']
   im=ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert('RGB');im=ImageOps.fit(im,(128,128),Image.Resampling.LANCZOS,centering=(.5,.5))
   p=out/(r['id']+'.png');im.save(p);assert digest(p.read_bytes())==r['normalized_sha256']
   print('SOURCE_VERIFIED',r['id'],flush=True)
  except Exception:
   STOP.set();raise
 # At most two in flight, stop scheduling immediately on first error (including403/429).
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
  it=iter(rows);pending=set()
  for _ in range(2):pending.add(ex.submit(one,next(it)))
  while pending:
   done,pending=concurrent.futures.wait(pending,return_when=concurrent.futures.FIRST_COMPLETED)
   for f in done:f.result()
   if STOP.is_set():raise RuntimeError('preflight stopped')
   for _ in range(len(done)):
    r=next(it,None)
    if r is not None:pending.add(ex.submit(one,r))
 assert len(list(out.glob('*.png')))==len(rows)
 print('AE128_TRAIN_DATA_VERIFIED',len(rows),len({r['group'] for r in rows}),flush=True)
if __name__=='__main__':main()
