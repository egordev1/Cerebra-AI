"""One-request public train source gate; no retry or training on altered bytes."""
import argparse,collections,hashlib,io,json,re,urllib.parse,urllib.request,urllib.error,concurrent.futures,threading,socket
from pathlib import Path
from PIL import Image,ImageOps
ALLOW_LICENSES={'Public domain','CC0 1.0','CC BY 2.0'}
ALLOW_HOSTS={'live.staticflickr.com','www.fws.gov'}
CORE={'apple','cup','chair','car','cat','dog','bicycle','book'}
MAX_BYTES=4*1024*1024
MAX_TOTAL=200*1024*1024
STOP=threading.Event()
def digest(b):return hashlib.sha256(b).hexdigest()
class Abort(RuntimeError):pass
class SafeRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,req,fp,code,msg,headers,newurl):
  # No second source request: all redirects fail closed, even same-host.
  STOP.set();raise Abort('redirect rejected')
def gate(rows):
 counts=collections.Counter(r['category'] for r in rows)
 assert len(rows)>=48 and len({r['group'] for r in rows})>=24
 assert all(counts[k]>=3 for k in CORE) and all(4*v<=len(rows) for v in counts.values()),'category balance gate'
 return dict(counts)
def classify_error(e):
 if isinstance(e,Abort):return 'abort',str(e)
 if isinstance(e,urllib.error.HTTPError):
  if e.code in (403,429):return 'abort','HTTP '+str(e.code)
  if e.code==404 or 500<=e.code<=599:return 'reject','HTTP '+str(e.code)
  return 'abort','HTTP '+str(e.code)
 if isinstance(e,(TimeoutError,socket.timeout)):return 'reject','timeout'
 if isinstance(e,urllib.error.URLError) and isinstance(e.reason,(TimeoutError,socket.timeout)):return 'reject','timeout'
 return 'abort',type(e).__name__
def one(r,out,opener_factory=urllib.request.build_opener):
 if STOP.is_set():return None
 rid=r['id']
 def reject(reason):
  print('SOURCE_QUARANTINED',rid,reason,flush=True);return None
 try:
  req=urllib.request.Request(r['source_url'],headers={'User-Agent':'CerebraAI public licensed research (one exact source request; no retry)'})
  with opener_factory(SafeRedirect()).open(req,timeout=12) as res:
   raw=res.read(r['source_bytes']+1)
  actual=digest(raw)
  if len(raw)!=r['source_bytes'] or actual!=r['source_sha256']:
   return reject('source_integrity expected_length=%d observed_length=%d expected_sha=%s observed_sha=%s'%(r['source_bytes'],len(raw),r['source_sha256'],actual))
  im=ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert('RGB');im=ImageOps.fit(im,(128,128),Image.Resampling.LANCZOS,centering=(.5,.5))
  buf=io.BytesIO();im.save(buf,format='PNG');png=buf.getvalue();normalized=digest(png)
  if normalized!=r['normalized_sha256']:return reject('normalized_integrity expected_sha=%s observed_sha=%s'%(r['normalized_sha256'],normalized))
  if STOP.is_set():return None
  p=out/(rid+'.png');p.write_bytes(png)
  print('SOURCE_VERIFIED',rid,flush=True);return r
 except Exception as e:
  action,reason=classify_error(e)
  if action=='reject':return reject(reason)
  STOP.set(); print('SOURCE_ABORT',rid,reason,flush=True);raise Abort(reason) from None
def main():
 a=argparse.ArgumentParser();a.add_argument('--manifest',required=True);a.add_argument('--out',required=True);a.add_argument('--effective-manifest',required=True);args=a.parse_args();rows=json.load(open(args.manifest))['rows'];out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
 assert all(r['split']=='train' for r in rows)
 assert len({r['id'] for r in rows})==len(rows) and len({r['source_sha256'] for r in rows})==len(rows)
 assert len(rows)==61 and sum(r['source_bytes'] for r in rows)<=MAX_TOTAL;gate(rows)
 for r in rows:
  assert re.fullmatch(r'[A-Za-z0-9_-]{1,70}',r['id']) and r['license'] in ALLOW_LICENSES and r['author'] and r['source_page']
  assert re.fullmatch(r'[a-f0-9]{64}',r['source_sha256']) and re.fullmatch(r'[a-f0-9]{64}',r['normalized_sha256'])
  assert isinstance(r['source_bytes'],int) and 1<=r['source_bytes']<=MAX_BYTES
  u=urllib.parse.urlparse(r['source_url']);hosts=set(r['allowed_hosts'])
  assert hosts and hosts<=ALLOW_HOSTS and u.hostname in hosts and u.scheme=='https' and u.port in (None,443) and not u.username and not u.password
  assert r['category'] in CORE|{'bird','umbrella'}
 good=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
  it=iter(rows);pending=set()
  for _ in range(2):pending.add(ex.submit(one,next(it),out))
  while pending:
   done,pending=concurrent.futures.wait(pending,return_when=concurrent.futures.FIRST_COMPLETED)
   for f in done:
    r=f.result()
    if r:good.append(r)
   if STOP.is_set():raise Abort('preflight stopped')
   for _ in range(len(done)):
    r=next(it,None)
    if r is not None:pending.add(ex.submit(one,r,out))
 assert not STOP.is_set()
 good.sort(key=lambda r:r['id']);counts=gate(good)
 assert len(list(out.glob('*.png')))==len(good)
 effective=dict(schema='uria-ae-effective-train-r2-v1',rows=good,source_manifest_sha256=digest(Path(args.manifest).read_bytes()),category_counts=counts)
 ep=Path(args.effective_manifest)
 with ep.open('x') as h:json.dump(effective,h,ensure_ascii=False,indent=2)
 print('AE128_TRAIN_DATA_VERIFIED',len(good),len({r['group'] for r in good}),json.dumps(counts), 'effective_sha',digest(ep.read_bytes()),flush=True)
if __name__=='__main__':main()
