"""Colab CPU. Retrieve only population counts, with previous hashes as readback checks."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from hashlib import sha256
import time,json
import h5py,remfile,numpy as np
from pairs import read
from survey import source


def load(r):
    key = r["asset"]
    base = {k:r[k] for k in ("asset","animal","sha256","ds")}
    if r["ds"]=="001695":
        if r["area"]=="CA3":
            u = r["units"]
            got = read(dict(r,day=r["group"],units=u["CA3"],arrays={"counts":r["hashes"]["CA3"]},
                            ca1_ids=" ".join(u["CA1"]),ca1_hash=r["hashes"]["CA1"]))
            label = "staged_CA3"
        else:
            got = read(dict(r,day=r["group"]))
            label = "unstaged_DG"
        assert all(got[k]==r[k] for k in ("starts","hashes","units"))
        return dict(base,group=label,blocks=len(got["starts"]),hashes=got["hashes"],
                    n={k:len(v) for k,v in got["units"].items()})
    url,m = source(r["ds"],{"asset_id":key})
    assert m["digest"]["dandi:sha2-256"]==r["sha256"]
    with remfile.File(url) as z,h5py.File(z,"r") as f:
        u = f["units"]
        area = u["region"].asstr()[:]
        t = np.r_[0,u["spike_times_index"][:]].astype(int)
        raw = u["spike_times"][:]
    bins = np.array(r["starts"])[:,None]+np.arange(501)*.04-1e-10
    data = {}
    for a in r["arrays"]:
        ids = np.flatnonzero(area==a)
        x = np.stack([np.diff(np.searchsorted(raw[t[i]:t[i+1]],bins),axis=1) for i in ids],axis=2)
        assert x.min()>=0 and x.max()<256
        data[a] = x.astype("uint8")
    hashes = {a:sha256(v.tobytes()).hexdigest() for a,v in data.items()}
    if r["ds"]=="000003":
        assert r["arrays"]==hashes
    np.savez_compressed(key+".npz",**data)
    return dict(base,group=r["day"],blocks=len(bins),hashes=hashes,n={a:v.shape[-1] for a,v in data.items()})


def run(r):
    cache = Path(r["asset"]+".validated")
    if cache.exists():
        return json.loads(cache.read_text())
    for i in range(3):
        try:
            ans = load(r)
            cache.write_text(json.dumps(ans))
            return ans
        except (OSError,TimeoutError):
            if i==2:
                raise
            time.sleep(3)


if __name__=="__main__":
    keep = {r["asset"] for r in json.load(open("reference.json")) if r["status"]=="ok"}
    tasks = [dict(r,ds="000003") for r in json.load(open("reserved.json")) if r["asset"] in keep]
    tasks += [r for r in json.load(open("pairs.json")) if r["ds"]=="001695"]
    for r in json.load(open("sites.json")):
        if len(r.get("starts",[]))>=30:
            keys = [k for k in ("hpc","ca3","acg","ls") if r["units"].get(k,0)>=4]
            tasks.append(dict(r,sha256=r["sha"],arrays=keys,day="staged_field"))
    assert len({r["asset"] for r in tasks})==len(tasks)>=57
    assert all(np.diff(r["starts"]).min()>=20-1e-7 for r in tasks)
    with ProcessPoolExecutor(4) as pool:
        rows=list(pool.map(run,tasks))
    assert sum(r["blocks"] for r in rows if r["ds"]=="000003")==8234
    for group in sorted({r["group"] for r in rows}):
        q=[r for r in rows if r["group"]==group]
        print(group,len(q),len({r["animal"] for r in q}),sum(r["blocks"] for r in q))
    Path("counts.json").write_text(json.dumps(rows,indent=1))
