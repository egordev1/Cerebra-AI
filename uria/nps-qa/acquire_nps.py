"""One-off bounded public NPS architecture source acquisition and visual QA, no training."""
import argparse,concurrent.futures,hashlib,io,json,re,threading,time,urllib.error,urllib.parse,urllib.request
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw,ImageFont
MAX_FILES=40;MAX_BYTES=4*1024*1024
HOST='www.nps.gov'
stop=threading.Event()
def sha(b):return hashlib.sha256(b).hexdigest()
def valid_url(url):
 u=urllib.parse.urlparse(url)
 return u.scheme=='https' and u.hostname==HOST and u.port in (None,443) and not u.username and not u.password and not u.query and not u.fragment and u.path.startswith('/features/yell/slidefile/') and u.path.lower().endswith(('.jpg','.jpeg'))
class NoOutsideRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,req,fp,code,msg,headers,newurl):
  if not valid_url(newurl):raise RuntimeError('unapproved redirect')
  return urllib.request.Request(newurl,headers=dict(req.header_items()),method='GET')
def dhash(im):
 tiny=im.convert('L').resize((9,8),Image.Resampling.LANCZOS);v=list(tiny.getdata());return ''.join('1' if v[y*9+x]>v[y*9+x+1] else '0' for y in range(8) for x in range(8))
def fetch(r):
 if stop.is_set():return dict(id=r['id'],status='not_requested_after_denial')
 t=time.monotonic()
 try:
  req=urllib.request.Request(r['url'],method='GET',headers={'User-Agent':'CerebraAI public NPS architecture QA, one request, no retries'})
  with urllib.request.build_opener(NoOutsideRedirect()).open(req,timeout=12) as res:
   if res.status!=200:raise RuntimeError('unexpected_http_status')
   length=res.headers.get('Content-Length')
   if length and int(length)>MAX_BYTES:raise RuntimeError('declared_size_exceeds_cap')
   raw=res.read(MAX_BYTES+1)
   if len(raw)>MAX_BYTES or raw[:2]!=b'\xff\xd8':raise RuntimeError('size_or_magic')
   mime=res.headers.get('Content-Type','')
   if not mime.lower().startswith('image/jpeg'):raise RuntimeError('unexpected_mime')
  img=Image.open(io.BytesIO(raw));img.verify();img=ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert('RGB');w,h=img.size
  if min(w,h)<128 or w*h>40_000_000:raise RuntimeError('dimensions_outside_cap')
  norm=ImageOps.fit(img,(128,128),Image.Resampling.LANCZOS,centering=(.5,.5));bio=io.BytesIO();norm.save(bio,format='PNG');norm_bytes=bio.getvalue()
  full=img.copy();full.thumbnail((128,128),Image.Resampling.LANCZOS)
  metadata=dict(**r,status='verified',source_bytes=len(raw),source_sha256=sha(raw),normalized_sha256=sha(norm_bytes),width=w,height=h,mime=mime,dhash=dhash(norm),seconds=time.monotonic()-t)
  # Never persist raw JPEG or full-resolution image in artifact/output folder.
  return metadata,full,norm
 except urllib.error.HTTPError as e:
  if e.code in (403,429):stop.set()
  return dict(id=r['id'],status='http_error',http_status=e.code,no_retry=True,seconds=time.monotonic()-t)
 except Exception as e:
  return dict(id=r['id'],status='error',error=type(e).__name__,reason=str(e)[:80],no_retry=True,seconds=time.monotonic()-t)
def main():
 a=argparse.ArgumentParser();a.add_argument('--manifest',required=True);a.add_argument('--out',required=True);args=a.parse_args()
 items=json.load(open(args.manifest))['items'];assert 1<=len(items)<=MAX_FILES
 assert len({r['url'] for r in items})==len(items) and len({r['id'] for r in items})==len(items)
 for r in items:
  assert re.fullmatch(r'[A-Za-z0-9_-]{1,60}',r['id']) and valid_url(r['url'])
  assert r['license']=='Public domain' and r['credit'] and r['group'] and r['source_page'].startswith('https://www.nps.gov/') and r['license_source'].startswith('https://www.nps.gov/')
 out=Path(args.out);out.mkdir(parents=True,exist_ok=True);start=time.monotonic();results=[];images=[];seen=set();pending={};idx=0
 # Two concurrent requests maximum; do not submit any further request after denominator/denial signal.
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
  while pending or (idx<len(items) and not stop.is_set()):
   while idx<len(items) and len(pending)<2 and not stop.is_set() and time.monotonic()-start<210:
    r=items[idx];idx+=1;pending[ex.submit(fetch,r)]=r
   if not pending:break
   done,_=concurrent.futures.wait(pending,return_when=concurrent.futures.FIRST_COMPLETED)
   for fut in done:
    r=pending.pop(fut);result=fut.result()
    if isinstance(result,tuple):
     meta,img,norm=result
     if meta['source_sha256'] in seen:meta['status']='exact_duplicate'
     else:seen.add(meta['source_sha256']);images.append((meta,img,norm))
     results.append(meta)
    else:results.append(result)
    print('NPS_QA_ITEM',json.dumps({k:v for k,v in results[-1].items() if k in ('id','status','http_status','source_sha256','width','height','source_bytes','seconds')}),flush=True)
 for r in items[idx:]:results.append(dict(id=r['id'],status='not_requested_after_denial_or_timecap'))
 font=ImageFont.load_default()
 for page in range((len(images)+19)//20):
  batch=images[page*20:(page+1)*20];sheet=Image.new('RGB',(1064,170*((len(batch)+3)//4)+44),'#202830');d=ImageDraw.Draw(sheet)
  d.text((10,8),'NPS public-domain archive • actual source thumbnail (left) and 128 crop (right) • visual QA only',font=font,fill='white')
  for j,(r,img,norm) in enumerate(batch):
   x=j%4*266;y=j//4*170+34;sheet.paste(img,(x+4+(128-img.width)//2,y+(128-img.height)//2));sheet.paste(norm,(x+134,y));d.text((x+4,y+130),r['id'][:35],font=font,fill='white');d.text((x+4,y+145),r['group'][:37],font=font,fill='#a8d7ce')
  sheet.save(out/f'contact-{page+1}.png')
 report=dict(approved_items=len(items),attempted=idx,verified_unique=len(images),groups=len({r['group'] for r,_,_ in images}),denial_stop=stop.is_set(),elapsed_seconds=time.monotonic()-start,items=results,limitations='Source acquisition only. Public-domain NPS credited per item, reduced contact sheets + metadata/hash only. No raw JPEGs/full-resolution images in artifact. Visual QA and independent source split required; unknown photographer groups use subject/location, not author-disjoint claim.')
 (out/'source-manifest.json').write_text(json.dumps(report,indent=2,ensure_ascii=False));print('NPS_QA_COMPLETE',json.dumps({k:v for k,v in report.items() if k!='items'}),flush=True)
 if stop.is_set():raise SystemExit(2)
if __name__=='__main__':main()
