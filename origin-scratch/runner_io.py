"""Public train/dev exact-source interface. No private audit rows, no retries."""
import argparse,hashlib,io,json,pathlib,re,urllib.parse,urllib.request,concurrent.futures,threading
from PIL import Image,ImageOps
HOST='amazon-berkeley-objects.s3.us-east-1.amazonaws.com'
INAT_HOST='inaturalist-open-data.s3.amazonaws.com'
INAT_PATH=re.compile(r'/photos/[0-9]+/medium\.jpg\Z')
PATH=re.compile(r'/images/(small|original)/[0-9a-f]{2}/[0-9a-f]{8}\.jpg\Z')
SPIN_PATH=re.compile(r'/spins/original/([0-9a-f]{2})/([0-9a-f]{8})/([0-9a-f]{8})_06\.jpg\Z')
def spin_path_allowed(path):
 m=SPIN_PATH.fullmatch(path)
 return bool(m and m[1]==m[2][:2] and m[2]==m[3])
HEX=re.compile(r'[0-9a-f]{64}\Z')
MAX_BYTES=4*1024*1024
def sha(x):return hashlib.sha256(x).hexdigest()
class AbortRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,*a,**k):raise ValueError('redirect forbidden')
def check_row(r):
 required={'id','source_url','allowed_path','source_bytes','source_sha256','normalized_sha256','source_width','source_height','crop_box','license','license_url','credit','category','split','group'}
 if set(r) not in (required,required|{'normalization'}):raise ValueError('unexpected/missing row fields')
 normalization=r.get('normalization','square_crop_v1')
 if normalization not in ('square_crop_v1','aspect_pad_v1','aspect_pad_114_v1'):raise ValueError('normalization')
 if not re.fullmatch(r'[A-Za-z0-9_-]{1,80}',r['id']) or not r['group'] or r['split'] not in ('train','dev'):raise ValueError('id/split/group')
 u=urllib.parse.urlparse(r['source_url'])
 if u.scheme!='https' or u.query or u.fragment or u.params or u.path!=r['allowed_path']:raise ValueError('domain/path denied')
 if u.netloc==HOST and (PATH.fullmatch(u.path) or spin_path_allowed(u.path)):
  if spin_path_allowed(u.path) and normalization not in ('aspect_pad_v1','aspect_pad_114_v1'):raise ValueError('spin requires reviewed aspect pad')
  if r['license']!='CC BY 4.0' or r['license_url']!='https://creativecommons.org/licenses/by/4.0/' or 'Amazon.com' not in r['credit']:raise ValueError('ABO attribution')
 elif u.netloc==INAT_HOST and INAT_PATH.fullmatch(u.path):
  rights={'CC0 1.0':'https://creativecommons.org/publicdomain/zero/1.0/','CC BY 4.0':'https://creativecommons.org/licenses/by/4.0/','CC BY 3.0':'https://creativecommons.org/licenses/by/3.0/','CC BY 2.0':'https://creativecommons.org/licenses/by/2.0/'}
  if r['license'] not in rights or r['license_url']!=rights[r['license']] or not isinstance(r['credit'],str) or not r['credit'].strip():raise ValueError('individual photo rights/attribution')
 else:raise ValueError('domain/path denied')
 if not HEX.fullmatch(r['source_sha256']) or not HEX.fullmatch(r['normalized_sha256']) or not 1<=r['source_bytes']<=MAX_BYTES:raise ValueError('hash/size')
 w,h=r['source_width'],r['source_height'];b=r['crop_box']
 if type(w)!=int or type(h)!=int or min(w,h)<128 or w*h>40_000_000:raise ValueError('image dimensions')
 if len(b)!=4 or any(type(x)!=int for x in b) or not (0<=b[0]<b[2]<=w and 0<=b[1]<b[3]<=h and min(b[2]-b[0],b[3]-b[1])>=128):raise ValueError('crop')
 if normalization=='square_crop_v1' and b[2]-b[0]!=b[3]-b[1]:raise ValueError('square crop required')
 if normalization=='aspect_pad_114_v1' and b!=[0,0,w,h]:raise ValueError('reviewed full-frame padding required')
def validate_public(m):
 if set(m)!={'rows','classes','private_final_gate'}:raise ValueError('unexpected manifest keys')
 classes=m['classes'];rows=m['rows']
 if len(classes)!=2 or len(set(classes))!=2 or any(not re.fullmatch(r'[A-Za-z0-9_-]{1,32}',x) for x in classes) or len(rows)>64:raise ValueError('classes or count')
 for r in rows:
  check_row(r)
  if r['category'] not in classes:raise ValueError('category')
 if sum(r['source_bytes'] for r in rows)>200*1024*1024:raise ValueError('total source size')
 for key in ('id','group','source_sha256','normalized_sha256','source_url'):
  if len({r[key] for r in rows})!=len(rows):raise ValueError('duplicate '+key)
 for sp,minimum in [('train',8),('dev',4)]:
  for cl in classes:
   if sum(r['split']==sp and r['category']==cl for r in rows)<minimum:raise ValueError('group gate')
 g=m['private_final_gate']
 if set(g)!={'group_counts','registry_sha256','verified'} or g['verified'] is not True or not HEX.fullmatch(g['registry_sha256']) or set(g['group_counts'])!=set(classes) or any(type(v)!=int or v<4 for v in g['group_counts'].values()):raise ValueError('offline digest/count gate not approved')
 return True
def materialize(r,open_once=None):
 check_row(r)
 if open_once is None:open_once=urllib.request.build_opener(AbortRedirect()).open
 req=urllib.request.Request(r['source_url'],headers={'User-Agent':'CerebraAI licensed source verify once; no retry'})
 with open_once(req,timeout=30) as res:
  if res.status!=200 or res.headers.get('Content-Type','').split(';')[0].lower()!='image/jpeg':raise ValueError('status/type')
  raw=res.read(r['source_bytes']+1)
 if len(raw)!=r['source_bytes'] or sha(raw)!=r['source_sha256'] or raw[:2]!=b'\xff\xd8':raise ValueError('source length/hash/magic')
 with Image.open(io.BytesIO(raw)) as im:
  if im.format!='JPEG':raise ValueError('not JPEG')
  im.verify()
 with Image.open(io.BytesIO(raw)) as im:
  im=ImageOps.exif_transpose(im).convert('RGB')
  if im.size!=(r['source_width'],r['source_height']):raise ValueError('geometry')
  crop=im.crop(tuple(r['crop_box']))
  if r.get('normalization','square_crop_v1')=='aspect_pad_114_v1':
   im.thumbnail((114,114),Image.Resampling.LANCZOS);norm=Image.new('RGB',(128,128),'white');norm.paste(im,((128-im.width)//2,(128-im.height)//2))
  elif r.get('normalization','square_crop_v1')=='aspect_pad_v1':
   scaled=ImageOps.contain(crop,(128,128),Image.Resampling.LANCZOS);norm=Image.new('RGB',(128,128),(255,255,255));norm.paste(scaled,((128-scaled.width)//2,(128-scaled.height)//2))
  else:norm=crop.resize((128,128),Image.Resampling.LANCZOS)
 b=io.BytesIO();norm.save(b,format='PNG');png=b.getvalue()
 if sha(png)!=r['normalized_sha256']:raise ValueError('crop hash mismatch')
 return png
def fetch_all(rows,out,materializer=materialize):
 # Limit outstanding requests to two, including already-started jobs after a failure.
 stop=threading.Event()
 def worker(r):
  if stop.is_set():return None
  try:
   png=materializer(r)
   if not stop.is_set():
    (out/(r['id']+'.png')).write_bytes(png)
    print('SOURCE_VERIFIED',r['id'],flush=True)
   return r
  except Exception as e:
   stop.set();print('SOURCE_ABORT',r['id'],type(e).__name__,flush=True);raise
 it=iter(rows);accepted=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
  pending=set()
  for _ in range(2):
   r=next(it,None)
   if r is not None and not stop.is_set():pending.add(ex.submit(worker,r))
  while pending:
   done,pending=concurrent.futures.wait(pending,return_when=concurrent.futures.FIRST_COMPLETED)
   for f in done:
    result=f.result()
    if result is not None:accepted.append(result)
   if stop.is_set():raise ValueError('source failure, no new requests')
   for _ in range(len(done)):
    r=next(it,None)
    if r is not None and not stop.is_set():pending.add(ex.submit(worker,r))
 if stop.is_set() or len(accepted)!=len(rows) or len(list(out.glob('*.png')))!=len(rows):raise ValueError('source gate incomplete')
 return accepted
def main():
 a=argparse.ArgumentParser();a.add_argument('--manifest',required=True);a.add_argument('--out',required=True);a.add_argument('--expected-sha',required=True);args=a.parse_args()
 p=pathlib.Path(args.manifest);raw=p.read_bytes()
 if sha(raw)!=args.expected_sha:raise ValueError('manifest digest')
 m=json.loads(raw);validate_public(m);out=pathlib.Path(args.out);out.mkdir(exist_ok=False)
 fetch_all(m['rows'],out)
 print('ORIGIN_PUBLIC_SOURCE_GATE_PASS',len(m['rows']),flush=True)
if __name__=='__main__':main()
