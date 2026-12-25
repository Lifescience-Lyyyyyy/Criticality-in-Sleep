"""Inspect unit-level areas, author states and acquisition clocks before external testing."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import h5py,remfile,numpy as np
from survey import source,V,assets
V["001880"]="0.261007.1849"

def check(item):
    ds,r=item
    url,m = source(ds,r)
    row=dict(ds=ds,asset_id=r["asset_id"],path=r["path"],version=V[ds],sha256=m["digest"]["dandi:sha2-256"])
    with remfile.File(url) as z,h5py.File(z,"r") as f:
        row["subject"]=f["general/subject/subject_id"].asstr()[()]
        row["blocks"]=list(f.get("intervals",{}))
        row["behavior"]=list(f.get("processing/behavior",{}))
        row["units"]=list(f.get("units",{}))
        row["time"]=f["session_start_time"].asstr()[()]
        row["desc"]=f["session_description"].asstr()[()][:300]
        if "units/cell_area" in f:
            row["areas"]=dict(Counter(f["units/cell_area"].asstr()[:]))
        if "intervals/SleepStates" in f:
            t=f["intervals/SleepStates"]
            row["fields"] = list(t)
            for k in t:
                if isinstance(t[k],h5py.Dataset):row[k]=str(t[k][:5])[:320]
    return row

if __name__=="__main__":
    tasks=[]
    for ds in ("001695","001880"):
        aa=assets(ds)
        print(ds,len(aa),[r["path"] for r in aa[:3]],flush=True)
        tasks += [(ds,r) for r in aa[:100 if ds=="001695" else 1]]
    with ThreadPoolExecutor(6) as pool:
        out=[]
        for i,r in enumerate(pool.map(check,tasks)):
            out.append(r)
            if not i or i==len(tasks)-1:print(r,flush=True)
            else:print(r["subject"],r["path"][-45:],r.get("areas"),r.get("fields"),flush=True)
    Path("external.json").write_text(json.dumps(out)+"\n")
