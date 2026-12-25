"""Read non-overlapping NREM intervals of all eligible simultaneous recordings on Colab."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from hashlib import sha256
import time,json
import h5py,remfile
import numpy as np
from screen import intervals
from fetch import AREAS
from survey import V,source


def extract(r,used):
    uid=r["asset_id"]
    url,meta=source(r["ds"],r)
    assert r["version"]==V["000003"] and meta["digest"]["dandi:sha2-256"]==r["sha256"]
    with remfile.File(url) as stream,h5py.File(stream,"r") as f:
        times=np.array(sorted(intervals(f,"000003")["NREM"]))
        assert len(times)==r["blocks"]["NREM"]
        free=times[(abs(times[:,None]-np.asarray(used)[None,:])>=20-1e-7).all(1)]
        assert len(free)+len(used)==len(times)
        n=min(240,len(free))
        row=dict(asset=uid,animal=r["subject"],path=r["path"],version=r["version"],sha256=r["sha256"],
                 day="reserve" if used else "other",m=r["m"],blocks=n,excluded=len(used))
        if n<12:
            return row
        t=free[np.linspace(0,len(free)-1,n).round().astype(int)]
        assert np.diff(t).min()>=20-1e-7
        u=f["units"]
        regions=u["region"].asstr()[:]
        edges=np.r_[0,u["spike_times_index"][:]].astype(int)
        raw=u["spike_times"][:]
    bins=t[:,None]+np.arange(501)*.04-1e-10
    data={}
    for area in AREAS:
        ids=np.flatnonzero(regions==area)
        assert len(ids)==r["units"][area] and len(ids)>=r["m"]>=5
        x=np.stack([np.diff(np.searchsorted(raw[edges[i]:edges[i+1]],bins),axis=1) for i in ids],axis=2)
        assert x.min()>=0 and x.max()<256 and x.sum()>0
        data[area]=x.astype("uint8")
    np.savez_compressed("rest_"+uid+".npz",**data)
    return dict(row,starts=t.tolist(),arrays={k:sha256(v.tobytes()).hexdigest() for k,v in data.items()})


def read(item):
    r,used=item
    out=Path("rest_"+r["asset_id"]+".meta")
    if not out.exists():
        for i in range(3):
            try:
                out.write_text(json.dumps(extract(r,used)))
                break
            except OSError:
                if i==2:
                    raise
                time.sleep(3)
    return json.loads(out.read_text())


if __name__=="__main__":
    used={r["asset_id"]:r["times"]["NREM"] for f in ("sources","repeat_sources")
          for r in json.load(open(f+".json")) if r["ds"]=="000003"}
    used.update({r["asset"]:r["starts"]["NREM"] for r in json.load(open("extra.json"))})
    rows=[r for r in json.load(open("screen.json")) if r["ds"]=="000003" and r["reason"]=="eligible"]
    assert len(used)==21 and len(rows)==39
    tasks=[(r,used.get(r["asset_id"],[])) for r in rows]
    with ProcessPoolExecutor(4) as pool:
        data=[]
        for r in pool.map(read,tasks):
            data.append(r)
            if len(data)%8==0:
                print(len(data),flush=True)
    Path("reserved.json").write_text(json.dumps(data,indent=2)+"\n")
    for day in ("reserve","other"):
        part=[r for r in data if r["day"]==day and r["blocks"]>=12]
        print(day,len(part),len(set(r["animal"] for r in part)),sum(r["blocks"] for r in part))
