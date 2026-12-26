"""Disjoint 20-block replicates, using the prior unit masks and count replay."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,time
import numpy as np
import h5py,remfile
from fresh import read,access,intervals,counts,spaced,digest,lfp_chunks,lfp_read

prior={r["asset"]:r for r in read("verified_transfer") if r["reason"]=="pass" and r["group"]=="test"}
earlier={r["asset"]:r for r in read("fresh") if r["reason"]=="pass"}


def sample(q):
    key=q["asset"]
    times=np.array([a for source in (prior,earlier,{key:q}) if key in source
                    for v in source[key]["times"] for a in v])
    url=access(dict(q,ds="000003"))
    with remfile.File(url) as remote,h5py.File(remote,"r") as f:
        assert f["session_start_time"].asstr()[()][:10]==q["date"]
        known=intervals(f,"000003")
        slots=[[t for t in sorted(known[s]) if np.all(abs(times-t)>=20-1e-7)] for s in ("WAKE","NREM")]
        assert min(map(len,slots))>=20
        t=np.array([spaced(v,20) for v in slots])
        assert np.diff(np.sort(np.r_[t.ravel(),times])).min()>=20-1e-7
        u=f["units"]
        ids=u["id"][:]
        ix=np.flatnonzero(np.isin(ids,q["unit"]))
        assert np.array_equal(ids[ix],q["unit"]) and np.array_equal(u["shank"][:][ix],q["shank"])
        assert (u["region"].asstr()[:][ix]=="DG").all()
        edges=np.r_[0,u["spike_times_index"][:]]
        raw=u["spike_times"][:]
        assert digest(counts(raw,edges,ix,np.array(q["times"])))==q["DG"]
        x=counts(raw,edges,ix,t)
        args=lfp_chunks(f,t.ravel())
    field=lfp_read(url,*args).reshape(2,20,-1)
    np.savez_compressed(key+".npz",DG=x,field=field)
    return dict(q,times=t.tolist(),DG=digest(x),field=digest(field),available=list(map(len,slots)))


def fetch(q):
    path=Path(q["asset"]+".done")
    if path.exists():return json.loads(path.read_text())
    for i in range(3):
        try:
            b=sample(q)
            path.write_text(json.dumps(b))
            print(b["animal"],b["date"],len(b["unit"]),flush=True)
            return b
        except (OSError,TimeoutError):
            if i==2:raise
            time.sleep(3)


if __name__=="__main__":
    v=[q for q in read("cohort") if q["group"]=="test" and q["reason"]=="pass"]
    assert len(v)==25 and len({q["animal"] for q in v})==7
    with ThreadPoolExecutor(6) as pool:
        b=list(pool.map(fetch,v))
    assert len({(q["animal"],q["date"]) for q in b})==24
    Path("replicate.json").write_text(json.dumps(b,indent=1)+"\n")
    print("All old counts reproduced. New recordings",len(b))
