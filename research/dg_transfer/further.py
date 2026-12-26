"""Inspect the textual hits and verify candidate NWB tables."""
from survey import get,source,assets,V
from segments import read
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import Counter
import re,json,h5py,remfile

def check(q):
    d=q["ds"]
    V[d]=q["version"]
    m=get('https://api.dandiarchive.org/api/dandisets/'+d+'/versions/'+V[d]+'/')
    s=q["name"]+" "+m.get("description","")
    tags=re.findall(r'\b(?:sleep\w*|rem|sws|nrem|non.rem|slow.wave|dentate|DG|granule cell)\b',s,re.I)
    a=dict(ds=d,keywords=tags)
    if not tags or d in ('000003','001695'):
        return a
    z=sorted(assets(d),key=lambda u:u['path'])
    a["nwb"]=len(z)
    a["examples"]=[]
    if not z:return a
    for i in sorted({0,len(z)//2,len(z)-1}):
        r=z[i]
        url,meta=source(d,r)
        with remfile.File(url) as f,h5py.File(f,'r') as h:
            p=dict(asset=r['asset_id'],path=r['path'],sha=meta['digest'].get('dandi:sha2-256'))
            for key in ('units','intervals','processing','processing/behavior','acquisition'):
                if key in h:p[key]=list(h[key])[:40]
            for key in ('units/region','units/location','units/cell_area','general/extracellular_ephys/electrodes/location'):
                if key in h and h5py.check_string_dtype(h[key].dtype):
                    p[key]=dict(Counter(h[key].asstr()[:]))
            a["examples"].append(p)
    return a

q=[r for r in read('search')['rows'] if 'hipp' in r['tags'] and {'state','dg'}.intersection(r['tags'])]
with ThreadPoolExecutor(4) as p:
    rows=list(p.map(check,q))
Path("inventory_detail.json").write_text(json.dumps(rows,indent=1)+"\n")
for r in rows:print(r['ds'],set(r['keywords']),r.get('nwb'),str((r.get('examples') or [{}])[0].get('intervals'))[:77])
