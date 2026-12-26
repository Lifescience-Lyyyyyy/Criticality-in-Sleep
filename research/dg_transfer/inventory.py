"""Anatomy and state eligibility only. No outcome measurements."""
import json,time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import h5py, remfile
from survey import source,V
from screen import intervals
from segments import read


def inspect(r):
    ds=r['ds']
    uid=r.get("asset_id",r.get("asset"))
    url,m=source(ds,{"asset_id":uid})
    sha=m["digest"]["dandi:sha2-256"]
    assert V[ds]==r["version"] and sha==r.get("sha",r.get("sha256"))
    a=dict(ds=ds,asset=uid,version=V[ds],sha256=sha,animal=r["path"].split("/")[0][4:],path=r["path"])
    with remfile.File(url) as z,h5py.File(z,"r") as f:
        u=f["units"]
        a["start"]=f["session_start_time"].asstr()[()]
        if ds=="000003":
            a["counts"]=dict(Counter(u["region"].asstr()[:]))
            use=u["region"].asstr()[:] == "DG"
            a["shanks"]=len(np.unique(u["shank"][:][use]))
            a["contacts"]=dict(Counter(f["general/extracellular_ephys/electrodes/location"].asstr()[:]))
            a["hilus"]=int(f["general/extracellular_ephys/electrodes/hilus_reference"][:].sum())
            a["probe"]=str(f["general/devices/probe"].attrs["description"])
            a["labels"]=dict(Counter(f["processing/behavior/brain_states/label"].asstr()[:]))
            a["blocks"]={k:len(s) for k,s in intervals(f,ds).items()}
        else:
            a["counts"]=dict(Counter(u["cell_area"].asstr()[:]))
            a["fields"]=list(f.get("intervals",{}))
            g=f.get("intervals/SleepStates")
            a["labels"]={} if g is None else dict(Counter(g["state"].asstr()[:]))
            a["blocks"]={} if g is None else dict(Counter(k for k,lo,hi in zip(g["state"].asstr()[:],g["start_time"][:],g["stop_time"][:]) for t in np.arange(lo+1,hi-21+1e-6,20)))
        return a


def scan(r):
    for i in range(3):
        try:
            return inspect(r)
        except (OSError,TimeoutError):
            if i==2:raise
            time.sleep(3)


if __name__=='__main__':
    old={q["animal"] for q in read("sessions") if q["state"]=="REM"}
    candidates=[r for r in read("screen") if r["ds"]=="000003" and r["subject"] not in old]
    ext=[r for r in read("audit")["rows"] if r["ds"]=="001695"]
    assert len(old)==7 and len(candidates)==38
    with ThreadPoolExecutor(6) as p:
        a=list(p.map(scan,candidates+ext))
    Path("coverage.json").write_text(json.dumps(a,indent=1)+"\n")
    for r in a:
        print(r["animal"],r.get("shanks"),r.get("hilus"),r["blocks"])
    print(Counter(r["probe"] for r in a if "probe" in r))
