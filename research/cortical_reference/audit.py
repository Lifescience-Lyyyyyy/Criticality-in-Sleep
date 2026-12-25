"""Metadata-only screen. Pilot files cannot exclude coverage in unsampled files."""
from survey import V,source,assets
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path
import json,remfile,h5py,numpy as np
for x in json.load(open("descriptions.json"))["records"]:
    V[x["id"]]=x["version"]
def check(pair):
    ds,r=pair
    cache=Path(r['asset_id']+'.screen')
    if cache.exists():
        return json.loads(cache.read_text())
    url,m=source(ds,r)
    out=dict(ds=ds,version=V[ds],asset=r["asset_id"],path=r["path"],sha=m["digest"].get("dandi:sha2-256"))
    with remfile.File(url) as z,h5py.File(z,"r") as f:
        for k in ("units","intervals","processing","processing/behavior","processing/ecephys","acquisition","general/extracellular_ephys/electrodes"):
            if k in f:
                out[k]=list(f[k])[:50]
        g=f.get("processing/ecephys/LFP")
        if g:
            out["lfp"]=list(g)[:12]
        for k in ["units/"+k for k in ("location","region","cell_area","brain_region","area","brainRegion","brain_area","brainRegionName","anatomical_label")]+["general/extracellular_ephys/electrodes/location"]:
            if k in f and h5py.check_string_dtype(f[k].dtype):
                out[k]=dict(Counter(f[k].asstr()[:]))
        out["session"]=str(f["session_description"][()])[:160]
    cache.write_text(json.dumps(out))
    return out
if __name__=="__main__":
    ids="000638 000165 000233 000718 000065 000061 001704 001771 000451 000987 000696 000218 000044 000059 000552 000213 001695 002096 000003".split()
    chosen=[]
    coverage={}
    with ThreadPoolExecutor(5) as pool:
        for ds,aa in zip(ids,pool.map(assets,ids)):
            aa=sorted(aa,key=lambda r:r["path"])
            coverage[ds]=len(aa)
            if ds=="000003":
                good={r["asset"] for r in json.load(open("reference.json"))}
                aa=[r for r in aa if r["asset_id"] in good]
            elif ds not in ("000638","001695"):
                aa=[aa[i] for i in np.linspace(0,len(aa)-1,min(3,len(aa))).round().astype(int)]
            chosen.extend((ds,r) for r in aa)
        print(coverage,len(chosen))
        rows=list(pool.map(check,chosen))
    Path("audit.json").write_text(json.dumps(dict(nwb=coverage,rows=rows),indent=1))
    for ds in ids:
        q=[r for r in rows if r["ds"]==ds]
        if not q:continue
        r=q[0]
        print(ds,len(q),str(r.get("intervals",""))[:35],str(r.get("processing/behavior",""))[:52],str([v for k,v in r.items() if k.startswith("units/")])[:57])
