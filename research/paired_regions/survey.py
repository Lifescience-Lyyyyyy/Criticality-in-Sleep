import json,urllib.request as u,concurrent.futures as cf
V={"000213":"0.261109.2219","000218":"0.261110.1911","000003":"0.261122.2143","000638":"0.250123.0354","001695":"0.260319.2023","000059":"0.261115.0311","000044":"0.261106.0236","000552":"0.261113.1035","000939":"0.261016.2310","000056":"0.261106.1949","000061":"0.250624.0426"}
def get(url):
 with u.urlopen(url,timeout=40) as f:return json.load(f)
def assets(ds):
 url="https://api.dandiarchive.org/api/dandisets/"+ds+"/versions/"+V[ds]+"/assets/?page_size=100&metadata=false"
 r=[]
 while url:
  p=get(url)
  r.extend([x for x in p["results"] if x["path"].endswith(".nwb")])
  url=p["next"]
 return r
from pathlib import Path
from collections import Counter
import h5py,numpy as np,remfile
def addr(ds,a):
 return "https://api.dandiarchive.org/api/dandisets/"+ds+"/versions/"+V[ds]+"/assets/"+a["asset_id"]+"/"
def source(ds,a):
 meta=get(addr(ds,a))
 return next(url for url in meta["contentUrl"] if url.startswith("https://dandiarchive.s3.amazonaws.com/")),meta
def inspect(ds):
 try:
  aa=sorted(assets(ds),key=lambda x:x["path"])
  Path(ds+".json").write_text(json.dumps(aa))
  a=aa[len(aa)//2]
  url,meta=source(ds,a)
  log=[a["path"],str(meta.get("description",""))[:210]]
  with remfile.File(url) as r,h5py.File(r,"r") as f:
   for path in ("intervals","processing","processing/behavior","units","acquisition","general/extracellular_ephys/electrodes","processing/ecephys"):
    if path in f:log.append(path+" "+str(list(f[path]))[:370])
   for path in ("units/region","units/location","units/brain_region","general/extracellular_ephys/electrodes/location","intervals/epochs/tags"):
    if path in f:log.append(path+" "+str(Counter(f[path][:].tolist()))[:325])
   log.append(str(f["session_description"][()])[:210])
  print(ds," ".join(log),flush=True)
 except Exception as e:
  print(ds,type(e).__name__,str(e)[:240],flush=True)
if __name__=="__main__":
 with cf.ThreadPoolExecutor(6) as pool:list(pool.map(inspect,["000003","000218","000638","001695","000044","000059","000939","000552","000213"]))
