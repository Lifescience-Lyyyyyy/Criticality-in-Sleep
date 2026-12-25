"""Audit anatomical LFP channels independently of unit labels."""
import numpy as np,h5py,remfile,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from survey import source
from screen import intervals

def check(r):
    uid=r["asset_id"]
    cache=Path(uid+".pilot")
    if cache.exists():return json.loads(cache.read_text())
    url,m=source(r["ds"],r)
    assert m["digest"]["dandi:sha2-256"]==r["sha256"]
    out=dict(ds=r["ds"],asset=uid,animal=r["subject"],path=r["path"],sha=r["sha256"],units=r["units"])
    with remfile.File(url) as z,h5py.File(z,"r") as f:
        g=f.get("processing/ecephys/LFP/lfp")
        e=f["general/extracellular_ephys/electrodes"]
        if g is not None:
            ix=g["electrodes"][:]
            loc=e["location"].asstr()[:][ix]
            out.update(loc=dict(Counter(loc)),chunks=g["data"].chunks,columns=list(e))
            ids=[i for i,l in enumerate(loc) if "cortex" in l.lower()]
            if ids:
                out.update(cortex=ids,groups=e["group_name"].asstr()[:][ix[ids]].tolist())
                if "processing/behavior/sleep_states" in f:
                    b=f["processing/behavior/sleep_states"]
                    out["labels"]=dict(Counter(b["label"].asstr()[:]))
                    out["starts"]=sorted(intervals(f,r["ds"])["NREM"])
    cache.write_text(json.dumps(out))
    return out
if __name__=="__main__":
    rows=[r for r in json.load(open("screen.json")) if r["ds"]=="000213" and
          (r.get("units",{}).get("hpc",0)>=4 or r.get("units",{}).get("ca3",0)>=4)]
    with ThreadPoolExecutor(5) as pool:
        data=list(pool.map(check,rows))
    Path("sites.json").write_text(json.dumps(data,indent=1))
    print(len(data))
    for r in data:
        if r.get("cortex"):
            print(r["animal"],r["asset"][:6],r["loc"],Counter(r["groups"]),len(r.get("starts",[])))
