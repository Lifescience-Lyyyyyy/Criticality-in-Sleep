"""Recover only staged time slots for inference and independent multi-area controls."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,time
import h5py,remfile
import numpy as np
import pandas as pd
from unitslope import read,digest,times
from screen import intervals,source,V
from plan import spaced
from extract import lfp_chunks,lfp_read
from pairs import read as external

STATES = ("WAKE","NREM","REM")
REGIONS = ("DG","CA3")


def staged(r):
    uid = r["asset"]
    old = {q["state"]:q for q in read("verified") if q["asset"]==uid and q["sample"]=="paired"}
    n = r["blocks"]
    info = next(q for q in read("screen") if q["asset_id"]==uid)
    url,m = source("000003",info)
    assert V["000003"]==info["version"] and m["digest"]["dandi:sha2-256"]==info["sha256"]
    units = pd.read_csv("units.csv")
    with remfile.File(url) as z,h5py.File(z,"r") as f:
        allowed = intervals(f,"000003")
        clock = {s:times(v) for s,v in old.items()}
        clock["WAKE"] = (spaced(sorted(allowed["WAKE"]),n) if r["day"]=="extra"
                         else times(dict(r,state="WAKE")))
        for s in STATES:
            assert len(clock[s])==(min(n,len(allowed[s])) if s=="WAKE" else n) and np.isin(clock[s],allowed[s]).all(),(uid,s)
        starts = np.concatenate([clock[s] for s in STATES])
        assert np.diff(np.sort(starts)).min()>=20-1e-7
        args = lfp_chunks(f,starts)
        u = f["units"]
        region = u["region"].asstr()[:]
        ids = u["id"][:]
        edges = np.r_[0,u["spike_times_index"][:]].astype(int)
        raw = u["spike_times"][:]
    d = {"starts":starts,"field":lfp_read(url,*args)}
    grid = starts[:,None]+np.arange(501)*.04-1e-10
    for a in REGIONS:
        ix = np.flatnonzero(region==a)
        q = units[(units.asset==uid)&(units.area==a)]
        assert np.array_equal(ids[ix],q.unit)
        c = np.stack([np.diff(np.searchsorted(raw[edges[i]:edges[i+1]],grid),axis=1)
                      for i in ix[q.clean.to_numpy()]],axis=2)
        assert 0<=c.min()<=c.max()<256
        d[a] = c.astype("uint8")
    out = []
    size = len(clock["WAKE"])
    split = np.cumsum([size,n])
    d = {k:np.split(v,split) for k,v in d.items()}
    for i,s in enumerate(STATES):
        h = {a:digest(d[a][i]) for a in (*REGIONS,"field")}
        if s!="WAKE":
            assert all(old[s][a]==v for a,v in h.items()) and old[s]["m"]==r["m"]
        if size<n:
            for arr in d.values():
                arr[i] = arr[i][np.linspace(0,len(arr[i])-1,size).round().astype(int)]
            h = {a:digest(d[a][i]) for a in (*REGIONS,"field")}
        out.append(dict(asset=uid,animal=r["animal"],state=s,m=r["m"],blocks=size,
                        starts=d["starts"][i].tolist(),sha256=info["sha256"],**h))
    np.savez_compressed(uid+".npz",**d)
    return out


def fetch(r):
    cache = Path(r["asset"]+".session")
    if cache.exists():
        return json.loads(cache.read_text())
    for attempt in range(3):
        try:
            if r.get("ds")=="001695":
                q = external(dict(r,day=r["group"]))
                assert all(r[k]==q[k] for k in ("units","hashes","starts"))
                assert set(q["hashes"])=={"DG","CA3","CA1","cortex"}
                out = [dict(asset=q["asset"],animal=q["animal"],state="unstaged",
                            blocks=len(q["starts"]),sha256=r["sha256"],**q["hashes"])]
            else:
                out = staged(r)
            cache.write_text(json.dumps(out))
            return out
        except (OSError,TimeoutError):
            if attempt==2:
                raise
            time.sleep(4)


if __name__=="__main__":
    items = [q for q in read("verified") if q["state"]=="REM"]
    controls = [q for q in read("pairs") if q["area"]=="explore" and q["ds"]=="001695"]
    assert len(items)==20 and len(controls)==3
    rows = []
    with ProcessPoolExecutor(4) as pool:
        for q in pool.map(fetch,items+controls):
            rows.extend(q)
            print(len(rows),q[0]["animal"],flush=True)
    assert len(rows)==63 and sum(r["blocks"] for r in rows[:60])==1470
    Path("sessions.json").write_text(json.dumps(rows,indent=1)+"\n")
