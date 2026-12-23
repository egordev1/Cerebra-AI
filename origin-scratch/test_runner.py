import unittest, tempfile, pathlib, hashlib, io, copy, urllib.error
from PIL import Image
import runner_io as r
def sha(x):return hashlib.sha256(x).hexdigest()
class MockResponse(io.BytesIO):
 status=200
 headers={'Content-Type':'image/jpeg'}
 def __enter__(self):return self
 def __exit__(self,*x):self.close()
class RunnerTests(unittest.TestCase):
 def setUp(self):
  raw=io.BytesIO();Image.new('RGB',(256,256),(30,70,100)).save(raw,format='JPEG');self.raw=raw.getvalue()
  norm=io.BytesIO();Image.open(io.BytesIO(self.raw)).convert('RGB').crop((0,0,256,256)).resize((128,128),Image.Resampling.LANCZOS).save(norm,format='PNG');self.norm=norm.getvalue()
  self.row=dict(id='test-1',source_url='https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/images/small/1c/1c413c58.jpg',allowed_path='/images/small/1c/1c413c58.jpg',source_bytes=len(self.raw),source_sha256=sha(self.raw),normalized_sha256=sha(self.norm),source_width=256,source_height=256,crop_box=[0,0,256,256],license='CC BY 4.0',license_url='https://creativecommons.org/licenses/by/4.0/',credit='Amazon.com; dataset builders credited',category='chair',split='train',group='g1')
 def test_exact_once_then_fail(self):
  calls=[]
  def good(req,timeout):calls.append(req.full_url);return MockResponse(self.raw)
  self.assertEqual(r.materialize(self.row,good),self.norm);self.assertEqual(len(calls),1)
  old=copy.deepcopy(self.row);old['source_sha256']='0'*64
  with self.assertRaises(ValueError):r.materialize(old,good)
  self.assertEqual(len(calls),2)
 def test_denial_redirect_and_magic(self):
  for code in (301,403,429,500):
   calls=[]
   def fail(req,timeout):calls.append(req.full_url);raise urllib.error.HTTPError(req.full_url,code,'mock',None,None)
   with self.assertRaises(Exception):r.materialize(self.row,fail)
   self.assertEqual(len(calls),1)
  x=copy.deepcopy(self.row);x['source_url']='https://example.invalid/images/small/1c/1c413c58.jpg'
  with self.assertRaises(ValueError):r.materialize(x,lambda *a,**k:self.fail('unexpected request'))
  x=copy.deepcopy(self.row);x['source_url']+='?anything=1'
  with self.assertRaises(ValueError):r.materialize(x,lambda *a,**k:self.fail('unexpected request'))
  raw=b'x'*len(self.raw);x=copy.deepcopy(self.row);x['source_sha256']=sha(raw)
  with self.assertRaises(ValueError):r.materialize(x,lambda *a,**k:MockResponse(raw))
 def test_inat_exact_photo_and_individual_rights(self):
  x=copy.deepcopy(self.row);x.update(source_url='https://inaturalist-open-data.s3.amazonaws.com/photos/123456789/medium.jpg',allowed_path='/photos/123456789/medium.jpg',license='CC BY 4.0',license_url='https://creativecommons.org/licenses/by/4.0/',credit='Photographer Example; iNaturalist photo 123456789')
  calls=[]
  def good(req,timeout):calls.append(req.full_url);return MockResponse(self.raw)
  self.assertEqual(r.materialize(x,good),self.norm);self.assertEqual(len(calls),1)
  z=dict(x,license='CC0 1.0',license_url='https://creativecommons.org/publicdomain/zero/1.0/',credit='iNaturalist photo 123456789')
  self.assertEqual(r.materialize(z,good),self.norm);self.assertEqual(len(calls),2)
  for bad in (dict(x,credit=''),dict(x,license='CC BY-NC 4.0'),dict(x,license_url='https://creativecommons.org/licenses/by-nc/4.0/'),dict(x,source_url='https://inaturalist-open-data.s3.amazonaws.com/photos/123456789/original.jpg',allowed_path='/photos/123456789/original.jpg'),dict(x,source_url='https://inaturalist-open-data.s3.amazonaws.com/photos/abc/medium.jpg',allowed_path='/photos/abc/medium.jpg'),dict(x,source_url=x['source_url']+'?q=1')):
   with self.assertRaises(ValueError):r.materialize(bad,lambda *a,**k:self.fail('unexpected request'))
 def test_spin_exact_06_and_aspect_pad(self):
  rawbuf=io.BytesIO();Image.new('RGB',(256,192),(30,70,100)).save(rawbuf,format='JPEG');raw=rawbuf.getvalue()
  im=Image.open(io.BytesIO(raw)).convert('RGB').resize((128,96),Image.Resampling.LANCZOS);canvas=Image.new('RGB',(128,128),(255,255,255));canvas.paste(im,(0,16));buf=io.BytesIO();canvas.save(buf,format='PNG');expected=buf.getvalue()
  path='/spins/original/1c/1c413c58/1c413c58_06.jpg'
  x=dict(self.row,source_url='https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com'+path,allowed_path=path,source_bytes=len(raw),source_sha256=sha(raw),normalized_sha256=sha(expected),source_width=256,source_height=192,crop_box=[0,0,256,192],normalization='aspect_pad_v1')
  calls=[]
  def good(req,timeout):calls.append(req.full_url);return MockResponse(raw)
  self.assertEqual(r.materialize(x,good),expected);self.assertEqual(len(calls),1)
  for bad in ('/spins/original/1d/1c413c58/1c413c58_06.jpg','/spins/original/1c/1c413c58/1c413c59_06.jpg','/spins/original/1c/1c413c58/1c413c58_07.jpg','/spins/small/1c/1c413c58/1c413c58_06.jpg'):
   with self.assertRaises(ValueError):r.materialize(dict(x,source_url='https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com'+bad,allowed_path=bad),lambda *a,**k:self.fail('unexpected request'))
  with self.assertRaises(ValueError):r.materialize(dict(x,normalization='stretch'),lambda *a,**k:self.fail('unexpected request'))
 def test_bounded_two_workers_fail_closed(self):
  import threading,time
  rows=[dict(self.row,id='r'+str(i)) for i in range(6)]
  with tempfile.TemporaryDirectory() as td:
   lock=threading.Lock();active=0;peak=0;calls=[]
   def slow(row):
    nonlocal active,peak
    with lock:active+=1;peak=max(peak,active);calls.append(row['id'])
    time.sleep(.015)
    with lock:active-=1
    return self.norm
   r.fetch_all(rows,pathlib.Path(td),slow)
   self.assertEqual(len(calls),6);self.assertEqual(len(set(calls)),6);self.assertLessEqual(peak,2);self.assertEqual(len(list(pathlib.Path(td).glob('*.png'))),6)
  with tempfile.TemporaryDirectory() as td:
   lock=threading.Lock();calls=[];bar=threading.Barrier(2)
   def fail_one(row):
    with lock:calls.append(row['id'])
    bar.wait(timeout=2)
    if row['id']=='r0':raise ValueError('integrity')
    time.sleep(.03);return self.norm
   with self.assertRaises(ValueError):r.fetch_all(rows,pathlib.Path(td),fail_one)
   self.assertEqual(set(calls),{'r0','r1'});self.assertEqual(len(calls),2)
 def test_spin_reviewed_114_margin(self):
  rawbuf=io.BytesIO();Image.new('RGB',(256,192),(30,70,100)).save(rawbuf,format='JPEG');raw=rawbuf.getvalue()
  im=Image.open(io.BytesIO(raw)).convert('RGB');im.thumbnail((114,114),Image.Resampling.LANCZOS);canvas=Image.new('RGB',(128,128),'white');canvas.paste(im,((128-im.width)//2,(128-im.height)//2));buf=io.BytesIO();canvas.save(buf,format='PNG');expected=buf.getvalue()
  path='/spins/original/1c/1c413c58/1c413c58_06.jpg'
  x=dict(self.row,source_url='https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com'+path,allowed_path=path,source_bytes=len(raw),source_sha256=sha(raw),normalized_sha256=sha(expected),source_width=256,source_height=192,crop_box=[0,0,256,192],normalization='aspect_pad_114_v1')
  self.assertEqual(r.materialize(x,lambda *a,**k:MockResponse(raw)),expected)
  with self.assertRaises(ValueError):r.materialize(dict(x,crop_box=[10,0,256,192]),lambda *a,**k:self.fail('unexpected request'))
 def test_manifest_no_audit_and_groups(self):
  rows=[]
  for sp,n in [('train',8),('dev',4)]:
   for cl in ('chair','lamp'):
    for i in range(n):
     k=len(rows);x=copy.deepcopy(self.row);x.update(id=f'r{k}',split=sp,category=cl,group=f'g{k}',source_sha256=f'{k:064x}',normalized_sha256=f'{k+100:064x}',source_url=f'https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/images/small/1c/{k:08x}.jpg',allowed_path=f'/images/small/1c/{k:08x}.jpg');rows.append(x)
  m=dict(rows=rows,classes=['chair','lamp'],private_final_gate=dict(group_counts={'chair':4,'lamp':4},registry_sha256='a'*64,verified=True))
  r.validate_public(m)
  for bad in (dict(m,rows=rows[:-1]),dict(m,rows=[dict(rows[0],split='audit')]+rows[1:]),dict(m,rows=[dict(rows[0],group=rows[1]['group'])]+rows[1:]),dict(m,private_final_gate=dict(group_counts={'chair':3,'lamp':4},registry_sha256='a'*64,verified=True)),dict(m,private_final_gate=dict(m['private_final_gate'],private_ids=['x']))):
   with self.assertRaises(ValueError):r.validate_public(bad)
if __name__=='__main__':unittest.main()
