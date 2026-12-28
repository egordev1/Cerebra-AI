"""One bounded licensed ABO experiment; no production promotion or private audit access."""
import concurrent.futures as cf
import hashlib, io, json, os, pathlib, random, re, time, urllib.parse, urllib.request, urllib.error, csv, gzip
import numpy as np
from PIL import Image, ImageOps, ImageDraw

ROOT = "https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com"
OUT = pathlib.Path(os.environ["RUNNER_TEMP"]) / "abo-expansion-candidates"
HOST = "amazon-berkeley-objects.s3.us-east-1.amazonaws.com"
LICENSE = "https://creativecommons.org/licenses/by/4.0/"
POLICY = ROOT + "/index.html"
CREDIT = "Amazon.com; dataset builders: Matthieu Guillaumin, Thomas Dideriksen, Kenan Deng, Himanshu Arora, Arnab Dhua, Xi (Brian) Zhang, Tomas Yago-Vicente, Jasmine Collins, Shubham Goel, Jitendra Malik"
DEADLINE = int(os.environ["JOB_START_EPOCH"]) + 1200
TARGET = 64  # candidate-only, no training
Image.MAX_IMAGE_PIXELS = 20_000_000

def valid_url(url):
    u=urllib.parse.urlsplit(url)
    return u.scheme=="https" and u.hostname==HOST and not u.username and not u.password and not u.fragment and u.port is None and not u.query

class RejectRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*a,**kw):
        raise ValueError("unexpected redirect from official ABO storage")

def get(path, cap):
    url=ROOT+"/"+path
    if not valid_url(url): raise ValueError("unexpected ABO host")
    req=urllib.request.Request(url,headers={"User-Agent":"CerebraAI-ABO-research/1.0"})
    with urllib.request.build_opener(RejectRedirect()).open(req,timeout=25) as res:
        if res.status!=200: raise ValueError("HTTP status")
        raw=res.read(cap+1)
    if not raw or len(raw)>cap: raise ValueError("response size")
    return raw

def sha(b): return hashlib.sha256(b).hexdigest()

def normalize(raw):
    with Image.open(io.BytesIO(raw)) as im:
        if im.format not in ("JPEG","PNG") or min(im.size)<128 or im.width*im.height>20_000_000: raise ValueError("image geometry")
        im.verify()
    with Image.open(io.BytesIO(raw)) as im:
        im=ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((114,114), Image.Resampling.LANCZOS)
        norm=Image.new("RGB",(128,128),"white")
        norm.paste(im,((128-im.width)//2,(128-im.height)//2))
    b=io.BytesIO();norm.save(b,format="PNG")
    return norm,b.getvalue()

def dhash(im):
    a=np.asarray(im.convert("L").resize((9,8),Image.Resampling.LANCZOS))
    return (a[:,1:]>a[:,:-1]).reshape(-1)

def duplicate(im, seen):
    h=dhash(im);rev=dhash(ImageOps.mirror(im))
    return any(min(int(np.count_nonzero(h!=x)),int(np.count_nonzero(rev!=x)))<=4 for x in seen)

def values(m,key):
    v=m.get(key,[])
    if isinstance(v,str): return [v]
    if not isinstance(v,list): return []
    return [str(x.get("value","")) if isinstance(x,dict) else str(x) for x in v]

def title_of(m):
    v=m.get("item_name",[])
    if isinstance(v,list):
        en=[str(x.get("value","")) for x in v if isinstance(x,dict) and str(x.get("language_tag","")).lower().startswith("en")]
        if en: return en[0]
    return ""

def group_of(m):
    # Keep known variants of a model within a single group where metadata permits.
    brand=" ".join(values(m,"brand")).strip().casefold()
    model=" ".join(values(m,"model_number")).strip().casefold()
    if brand and model: return "model:"+sha((brand+"|"+model).encode())[:24]
    if m.get("spin_id"): return "spin:"+str(m["spin_id"])
    return "item:"+str(m["item_id"])

def candidate(m, old_ids, old_spins, old_groups):
    item=str(m.get("item_id",""));image=m.get("main_image_id");title=title_of(m)
    kinds={v.upper() for v in values(m,"product_type")}
    if not re.fullmatch(r"[A-Z0-9]{10}",item) or not isinstance(image,str) or not image or item in old_ids or str(m.get("spin_id","")) in old_spins or group_of(m) in old_groups: return None
    if "CHAIR" not in kinds or not re.search(r"\b(?:chair|armchair)\b",title,re.I) or not re.search(r"\b(?:accent|armchair|arm chair|upholstered)\b",title,re.I): return None
    if re.search(r"cover|slipcover|cushion|replacement|repair|doll|miniature|stool|sofa|bench|table|accessor|chair mat|wheelchair|parts|ottoman|\bset\b|\bpair\b|\bpack\b|\b2 chairs\b|\btwo chairs\b|\bchaise\b|\bsectional\b",title,re.I): return None
    return {"id":item,"image_id":image,"title":title,"spin_id":str(m.get("spin_id","")),"group":group_of(m),"domain_name":str(m.get("domain_name",""))}

def verify_helpers():
    example={"item_id":"B000000001","main_image_id":"a","item_name":[{"language_tag":"en_US","value":"Upholstered accent chair"}],"product_type":[{"value":"CHAIR"}]}
    assert candidate(example,set(),set(),set())
    assert not candidate(example,{"B000000001"},set(),set())
    assert not candidate(dict(example,item_name=[{"language_tag":"en_US","value":"Set of two upholstered accent chairs"}]),set(),set(),set())
    assert not candidate(dict(example,item_name=[{"language_tag":"en_US","value":"Accent chair with ottoman"}]),set(),set(),set())
    assert not candidate(dict(example,item_name=[{"language_tag":"en_US","value":"Chair cover"}]),set(),set(),set())
    assert not valid_url("http://"+HOST+"/images/small/test.jpg")
    assert not valid_url("https://"+HOST+".other.example/test.jpg")
    assert not valid_url("https://somebody@"+HOST+"/test.jpg")
    print("ABO_HELPER_TESTS_PASS",flush=True)

def old_manifest_exclusions():
    ids=set();spins=set();hashes=set();groups=set();image_ids=set();names=[];phashes=[]
    pinned=[
        (pathlib.Path(os.environ["ORIGINAL_DATA"]), "441d5763af7c8f5ff08ceb389cd021249964fcbb2a63bdbca3fc69a11d018e1e",144),
        (pathlib.Path(os.environ["CLEAN_DATA"]), "3812d0127e3bc95115d15a1351a14858f520c9fc6b25f8379246843da37d4b5f",113)]
    prior_sets=[]
    for folder,expected,count in pinned:
        payload=(folder/"manifest.json").read_bytes()
        if sha(payload)!=expected: raise ValueError("prior manifest digest mismatch")
        rows=json.loads(payload)["rows"]
        if len(rows)!=count: raise ValueError("prior manifest row count")
        prior_sets.append({r["id"] for r in rows})
        names.append({"manifest_sha256":expected,"rows":count})
        for r in rows:
            ids.add(r["id"]);groups.add(r["group"]);image_ids.add(r["image_id"])
            if r.get("spin_id"):spins.add(r["spin_id"])
            for k in ("source_sha256","raw_sha256","normalized_sha256"):
                if r.get(k):hashes.add(r[k])
            p=folder/"dataset"/(r["id"]+".png")
            if sha(p.read_bytes())!=r["normalized_sha256"]:raise ValueError("prior image digest mismatch")
            with Image.open(p) as im:phashes.extend([dhash(im),dhash(ImageOps.mirror(im))])
    if len(prior_sets[0])!=144 or len(prior_sets[1])!=113 or not prior_sets[1]<=prior_sets[0]:raise ValueError("expected original and clean IDs")
    # All prior original IDs, including 31 rejected, plus older public manifests.
    for p in sorted(pathlib.Path(".").glob("*manifest.json")):
        m=json.loads(p.read_bytes());rows=m.get("rows",[])
        names.append({"path":p.name,"sha256":sha(p.read_bytes()),"rows":len(rows)})
        for r in rows:
            item=str(r.get("id","")).upper()
            if re.fullmatch(r"[A-Z0-9]{10}",item):ids.add(item)
            g=str(r.get("group",""))
            if g.startswith("abo-"):spins.add(g[4:])
            if g:groups.add(g)
            if r.get("spin_id"):spins.add(r["spin_id"])
            if r.get("image_id"):image_ids.add(r["image_id"])
            for k in ("source_sha256","raw_sha256","normalized_sha256"):
                if r.get(k):hashes.add(r[k])
    if len(ids)<144: raise RuntimeError("prior exclusion set incomplete")
    print("ABO_EXPANSION_EXCLUSIONS",len(ids),len(spins),len(hashes),len(image_ids),len(groups),len(phashes),flush=True)
    return ids,spins,hashes,groups,image_ids,phashes,names

def metadata(old_ids,old_spins):
    # 16 official gzip listing shards, one at a time; no unbounded image archive.
    candidates=[];old_groups=set();seen=0
    for i in range(16):
        if time.time()>DEADLINE-480: raise TimeoutError("metadata budget")
        raw=get(f"listings/metadata/listings_{i:x}.json.gz",32_000_000)
        with gzip.GzipFile(fileobj=io.BytesIO(raw)) as gz:
            for line in gz:
                seen+=1
                if len(line)>2_000_000 or seen>200_000: raise ValueError("listing metadata safety limit")
                m=json.loads(line)
                if str(m.get("item_id","")) in old_ids or str(m.get("spin_id","")) in old_spins:
                    if m.get("item_id"):old_groups.add(group_of(m))
                    continue
                r=candidate(m,old_ids,old_spins,set())
                if r:candidates.append(r)
        print("ABO_LISTING_SHARD",i,"candidates",len(candidates),flush=True)
    candidates=[r for r in candidates if r["group"] not in old_groups]
    # Select one recorded listing per product, stable across reruns.
    chosen={}
    for r in sorted(candidates,key=lambda x:(x["id"],x["domain_name"],x["image_id"])):
        chosen.setdefault(r["id"],r)
    rows=list(chosen.values());random.Random(20261228).shuffle(rows)
    return rows,old_groups

def image_index(rows):
    wanted={r["image_id"] for r in rows};out={}
    raw=get("images/metadata/images.csv.gz",40_000_000)
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as gz:
        reader=csv.DictReader(io.TextIOWrapper(gz,encoding="utf-8"))
        if not {"image_id","height","width","path"}.issubset(reader.fieldnames or []): raise ValueError("image metadata format")
        for i,x in enumerate(reader):
            if i>500_000:raise ValueError("image-index row cap")
            path=x["path"]
            if x["image_id"] in wanted and re.fullmatch(r"[0-9a-f]{2}/[0-9a-f]{8}\.(?:jpg|png)",path) and min(int(x["height"]),int(x["width"]))>=128:
                out[x["image_id"]]=path
    return out

def collect():
    # Download and preserve the actual release license, not a third-party label.
    license_bytes=get("LICENSE-CC-BY-4.0.txt",200_000)
    if b"Attribution 4.0 International" not in license_bytes and b"attribution/4.0" not in license_bytes.lower():
        raise ValueError("unexpected ABO release license")
    (OUT/"LICENSE-CC-BY-4.0.txt").write_bytes(license_bytes)
    (OUT/"ATTRIBUTION.txt").write_text(CREDIT+"\n"+POLICY+"\n"+LICENSE+"\nImages downscaled and aspect-padded to 128px. No endorsement implied.\n")
    old_ids,old_spins,old_hashes,prior_groups,old_images,old_phashes,previous=old_manifest_exclusions()
    rows,old_groups=metadata(old_ids,old_spins)
    index=image_index(rows);rows=[r for r in rows if r["image_id"] in index and r["image_id"] not in old_images and r["group"] not in prior_groups]
    print("ABO_NEW_CANDIDATES",len(rows),"old_model_groups",len(old_groups),flush=True)
    if len(rows)<TARGET: raise RuntimeError("not enough new catalog objects")
    accepted=[];groups=set();seen_images=set();raw_seen=set();norm_seen=set();phashes=list(old_phashes)
    for examined,r in enumerate(rows[:450],1):
        if time.time()>DEADLINE-420:break
        if r["group"] in groups or r["image_id"] in seen_images:continue
        path="images/small/"+index[r["image_id"]]
        try:
            raw=get(path,4_000_000);im,data=normalize(raw)
        except urllib.error.HTTPError as e:
            if e.code in (401,403,429):raise RuntimeError(f"official ABO storage refused request {e.code}; stopped") from e
            continue
        except (OSError,ValueError,Image.DecompressionBombError):continue
        rh,nh=sha(raw),sha(data)
        if rh in old_hashes or nh in old_hashes or rh in raw_seen or nh in norm_seen or duplicate(im,phashes):continue
        r=dict(r,source_url=ROOT+"/"+path,source_bytes=len(raw),raw_sha256=rh,normalized_sha256=nh,
               license="CC BY 4.0",license_url=LICENSE,credit="Amazon.com",modification="aspect padded and downscaled to 128px")
        groups.add(r["group"]);seen_images.add(r["image_id"]);raw_seen.add(rh);norm_seen.add(nh);phashes.extend([dhash(im),dhash(ImageOps.mirror(im))]);accepted.append((r,im,data))
        if len(accepted)==8:
            print("ABO_BATCH_PREFLIGHT_PASS",8,"examined",examined,flush=True)
            (OUT/"preflight.json").write_text(json.dumps({"eligible":8,"rows":[v[0] for v in accepted]},indent=2))
        if len(accepted)%20==0:print("ABO_ELIGIBLE",len(accepted),"examined",examined,flush=True)
        if len(accepted)>=TARGET:break
    if len(accepted)<TARGET:
        (OUT/"collection-status.json").write_text(json.dumps({"eligible":len(accepted),"target":TARGET,"training_started":False},indent=2))
        raise RuntimeError(f"dataset gate failed {len(accepted)}/{TARGET}; no training")
    random.Random(20261228).shuffle(accepted)
    manifest_rows=[]
    for i,(r,im,data) in enumerate(accepted):
        r["split"]="candidate"
        manifest_rows.append(r)
        (OUT/"dataset"/(r["id"]+".png")).write_bytes(data)
    assert len({r["id"] for r in manifest_rows})==TARGET
    assert not {r["id"] for r in manifest_rows}&old_ids
    assert len(groups)==len(seen_images)==len(raw_seen)==len(norm_seen)==TARGET
    manifest={"schema":1,"policy":POLICY,"license_url":LICENSE,"credit":CREDIT,"candidates":64,"training_started":False,
              "exclusion_manifests":previous,"old_ids_excluded":len(old_ids),"old_spin_groups_excluded":len(old_spins),
              "dedup":"one per product/model group; image id; exact raw and normalized hash; perceptual hash distance <=4 incl mirrors",
              "labeling":"candidate only; visual examination required before training; private audit not accessed",
              "rows":manifest_rows}
    mb=json.dumps(manifest,indent=2,ensure_ascii=False).encode()
    (OUT/"manifest.json").write_bytes(mb)
    sheet=Image.new("RGB",(8*140,8*150),"#222222");d=ImageDraw.Draw(sheet)
    for i,(r,im,_) in enumerate(accepted):
        x,y=(i%8)*140,(i//8)*150;sheet.paste(im.resize((128,128)),(x,y));d.text((x+1,y+130),r["id"],fill="white")
    sheet.save(OUT/"data-preview.png")
    print("ABO_EXPANSION_CANDIDATES_READY",TARGET,sha(mb),flush=True)
    return accepted,sha(mb)

if __name__=="__main__":
    OUT.mkdir(exist_ok=False);(OUT/"dataset").mkdir()
    verify_helpers()
    collect()
