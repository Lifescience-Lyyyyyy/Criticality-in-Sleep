"""One additional date per animal. Rank on recording metadata only."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from hashlib import sha256
import json
import h5py
import remfile
import numpy as np
from screen import intervals
from survey import source,V
from fetch import AREAS,STATES


def read_date(r):
    uid=r["asset_id"]
    url,meta=source(r["ds"],r)
    assert r["version"]==V["000003"] and meta["digest"]["dandi:sha2-256"]==r["sha256"]
    with remfile.File(url) as remote,h5py.File(remote,"r") as f:
        b=intervals(f,r["ds"])
        assert {s:len(t) for s,t in b.items()}==r["blocks"]
        n=min(30,min(len(b[s]) for s in STATES))
        starts={s:np.array(sorted(b[s]))[np.linspace(0,len(b[s])-1,n).round().astype(int)].tolist() for s in STATES}
        assert np.diff(sorted(starts["NREM"]+starts["REM"])).min()>=20-1e-7
        u=f["units"]
        regions=u["region"].asstr()[:]
        ids={a:np.flatnonzero(regions==a) for a in AREAS}
        assert all(len(ids[a])==r["units"][a] for a in AREAS)
        edges=np.r_[0,u["spike_times_index"][:]].astype(int)
        raw=u["spike_times"][:]
    arrays={}
    for a in AREAS:
        for s,t in starts.items():
            bins=np.array(t)[:,None]+np.arange(501)*.04-1e-10
            x=np.stack([np.diff(np.searchsorted(raw[edges[i]:edges[i+1]],bins),axis=1) for i in ids[a]],axis=2)
            assert x.min()>=0 and x.max()<256 and x.sum()>0
            arrays[a+"_"+s]=x.astype("uint8")
    np.savez_compressed(uid+".npz",**arrays)
    print(r["subject"],n,r["m"])
    return dict(asset=uid,animal=r["subject"],path=r["path"],sha256=r["sha256"],version=r["version"],
                m=r["m"],blocks=n,day="extra",units=r["units"],starts=starts,
                arrays={k:sha256(x.tobytes()).hexdigest() for k,x in arrays.items()})


if __name__=="__main__":
    sessions=json.load(open("sessions.json"))
    used={r["asset"] for r in sessions}
    animals=sorted({r["animal"] for r in sessions})
    pool=[r for r in json.load(open("screen.json"))
          if r["ds"]=="000003" and r["asset_id"] not in used and r["reason"]=="eligible"]
    def rank(r):
        return (-r["m"]*min(30,r["blocks"]["NREM"],r["blocks"]["REM"]),-r["m"],r["path"])
    chosen=[min((r for r in pool if r["subject"]==m),key=rank) for m in animals]
    assert len({r["asset_id"] for r in chosen})==7
    with ThreadPoolExecutor(4) as pool:
        rows=list(pool.map(read_date,chosen))
    Path("extra.json").write_text(json.dumps(rows,indent=2)+"\n")
