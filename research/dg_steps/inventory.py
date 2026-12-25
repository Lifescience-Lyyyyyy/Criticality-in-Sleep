"""Check eligibility and labels without reading spikes."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
from collections import Counter
import h5py, remfile, numpy as np
from screen import intervals
from survey import source, V, assets


def runs(tt):
    starts = set(tt)
    selected = []
    for x in sorted(tt):
        if (not selected or x>=selected[-1]+120) and all(x+20*i in starts for i in range(6)):
            selected.append(x)
    return selected


def check(r):
    ds = r["ds"]
    url,m = source(ds,r)
    assert r["sha256"]==m["digest"]["dandi:sha2-256"]
    row = {k:r[k] for k in ("ds","version","path","subject","asset_id","sha256","units")}
    with remfile.File(url) as z,h5py.File(z,"r") as f:
        where = "processing/behavior/"+("brain_states" if ds=="000003" else "sleep_states")
        if where not in f:
            return dict(row,n=0,status="no staging")
        b = f[where]
        row["states"] = dict(Counter(b["label"].asstr()[:]))
        t = intervals(f,ds)["NREM"]
        row.update(n=len(t),status="staged",runs=runs(t))
        if ds=="000003":
            g = f["processing/ecephys/LFP/lfp"]
            refs = np.flatnonzero(f["general/extracellular_ephys/electrodes/hilus_reference"][:][g["electrodes"][:]])
            row["refs"] = refs.tolist()
        else:
            e = f["general/extracellular_ephys/electrodes"]
            row["locations"] = dict(Counter(e["location"].asstr()[:]))
            row["channels"] = int(np.count_nonzero(e["ca3_channel"][:]))
    return row


if __name__=="__main__":
    old = json.load(open("sessions.json"))
    exclude = {a["asset"] for a in old}
    animals = {a["animal"] for a in old}
    rows = []
    for r in json.load(open("screen.json")):
        u = r.get("units",{})
        if r["ds"]=="000003":
            if (r["subject"] not in animals and u.get("DG",0)>=15) or (r["asset_id"] not in exclude and u.get("CA3",0)>=10) or r["asset_id"] in exclude:
                rows.append(r)
        elif r["ds"]=="000213" and "ca3" in u:
            rows.append(r)
    print("Candidates",len(rows),flush=True)
    with ThreadPoolExecutor(6) as pool:
        result = list(pool.map(check,rows))
    Path("inventory.json").write_text(json.dumps(result,allow_nan=False)+"\n")
    for a in sorted({r["subject"] for r in result}):
        t = [r for r in result if r["subject"]==a]
        if a.startswith("DT"):
            print(a,[(q["units"]["ca3"],q["n"],q.get("channels")) for q in t],t[0].get("locations"))
        else:
            print(a,len(t),max([len(q.get("runs",[])) for q in t]),sum(len(q.get("refs",[]))==1 and len(q.get("runs",[]))>=2 for q in t))
