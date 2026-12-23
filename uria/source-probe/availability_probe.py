"""One-off exact public HTTPS endpoint availability, never retries or reads full dataset."""
import urllib.request,urllib.parse,urllib.error,ssl,time,json
# Load reviewed allowlist; no arbitrary URL input or user credentials.
spec=json.load(open('approved-probe-urls.json'))
assert len(spec)==2 and {x['name'] for x in spec}=={'nps_jpeg','pd12m_metadata'}
class AllowedRedirect(urllib.request.HTTPRedirectHandler):
    def __init__(self,hosts):super().__init__();self.hosts=set(hosts)
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        u=urllib.parse.urlparse(newurl)
        if u.scheme!='https' or u.hostname not in self.hosts or u.username or u.password:raise RuntimeError('Unapproved redirect host')
        return urllib.request.Request(newurl,headers=dict(req.header_items()),method=req.get_method())
for x in spec:
    u=urllib.parse.urlparse(x['url']);assert u.scheme=='https' and u.hostname in x['allowed_hosts'] and not u.username and not u.password
    # No retry. Metadata uses HEAD; JPEG tests bounded 4096-byte range only.
    method='HEAD' if x['name']=='pd12m_metadata' else 'GET'
    headers={'User-Agent':'CerebraAI public licensed data availability check'}
    if method=='GET':headers['Range']='bytes=0-4095'
    req=urllib.request.Request(x['url'],method=method,headers=headers)
    opener=urllib.request.build_opener(AllowedRedirect(x['allowed_hosts']))
    start=time.monotonic()
    try:
        with opener.open(req,timeout=12) as res:
            status=res.status;kind=res.headers.get('Content-Type','');length=res.headers.get('Content-Length')
            finalhost=urllib.parse.urlparse(res.geturl()).hostname
            data=res.read(4096) if method=='GET' else b''
            print('AVAILABILITY_RESULT',json.dumps(dict(name=x['name'],status=status,host=finalhost,mime=kind,content_length=length,read_bytes=len(data),jpeg_magic=data[:2]==b'\xff\xd8' if data else None,seconds=time.monotonic()-start)),flush=True)
    except urllib.error.HTTPError as e:
        print('AVAILABILITY_RESULT',json.dumps(dict(name=x['name'],status=e.code,seconds=time.monotonic()-start,no_retry=True)),flush=True)
    except Exception as e:
        print('AVAILABILITY_RESULT',json.dumps(dict(name=x['name'],error=type(e).__name__,seconds=time.monotonic()-start,no_retry=True)),flush=True)
