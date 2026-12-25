"""Independent single-area test set, drawn from the previous NREM inventory."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib, json, time
import h5py, remfile
import numpy as np
from screen import intervals
from survey import V, source

V["001880"]="0.261007.1849"


def windows(f,ds):
    if ds=="000003":
        return intervals(f,ds)
    modern=ds=="001695"
    t=f["intervals/SleepStates" if modern else "processing/behavior/SleepStates"]
    labels=t["state" if modern else "label"].asstr()[:]
    pulses=f.get("acquisition/pulses")
    if pulses is not None:
        a,b=pulses["start_time"][:],pulses["stop_time"][:]
    out={"NREM":[],"REM":[]}
    for s,lo,hi in zip(labels,t["start_time"][:],t["stop_time"][:]):
        if s=="Non-REM":
            s="NREM"
        if s in out:
            out[s].extend(float(x) for x in np.arange(lo+1,hi-21+1e-6,20)
                          if pulses is None or not np.any((a<x+25)&(b>x-5)))
    return out


def fetch(r):
    ds,uid,area=r["ds"],r["asset"],r["area"]
    url,meta=source(ds,{"asset_id":uid})
    assert r["sha256"]==meta["digest"]["dandi:sha2-256"]
    with remfile.File(url) as z,h5py.File(z,"r") as f:
        w=windows(f,ds)
        assert len(w["NREM"])==r["n"]
        n=min(30,len(w["NREM"]),len(w["REM"]))
        info={k:r[k] for k in ("ds","asset","sha256","animal","area")}
        info.update(version=V[ds],available=[len(w[s]) for s in ("NREM","REM")],blocks=n)
        if n<6:
            return info
        starts={s:np.array(sorted(w[s]))[np.linspace(0,len(w[s])-1,n).round().astype(int)].tolist()
                for s in ("NREM","REM")}
        assert np.diff(sorted(starts["NREM"]+starts["REM"])).min()>=20-1.e-7
        field={"000003":"region","001695":"cell_area","001880":"location"}[ds]
        u=f["units"]
        ids=np.flatnonzero(u[field].asstr()[:]==area)
        assert list(map(str,u["id"][:][ids]))==r["units"] and len(ids)>=10
        edge=np.r_[0,u["spike_times_index"][:]].astype(int)
        raw=u["spike_times"][:]
    arrays={}
    for s,t in starts.items():
        bins=np.array(t)[:,None]+np.arange(501)*.04-1e-10
        x=np.stack([np.diff(np.searchsorted(raw[edge[i]:edge[i+1]],bins),axis=1) for i in ids],axis=2)
        assert x.min()>=0 and x.max()<256 and x.sum()>0
        arrays[s]=x.astype("uint8")
    np.savez_compressed(uid+".npz",**arrays)
    return dict(info,starts=starts,m=min(20,len(ids)),units=len(ids),
                arrays={s:hashlib.sha256(x.tobytes()).hexdigest() for s,x in arrays.items()})


def get(r):
    cache=Path(r["asset"]+".meta")
    if not cache.exists():
        for attempt in range(3):
            try:
                cache.write_text(json.dumps(fetch(r)))
                break
            except (OSError,TimeoutError):
                if attempt==2:
                    raise
                time.sleep(3)
    return json.loads(cache.read_text())


if __name__=="__main__":
    todo=[r for r in json.load(open("selected.json")) if r.get("day") in ("new","mouse1695","mouse1880")]
    assert len(todo)==63 and len({r["animal"] for r in todo})==19
    assert not {r["animal"] for r in todo}&{r["animal"] for r in json.load(open("sessions.json"))}
    with ProcessPoolExecutor(5) as pool:
        rows=[]
        for r in pool.map(get,todo):
            rows.append(r)
            if len(rows)%10==0:
                print(len(rows),flush=True)
    Path("external.json").write_text(json.dumps(rows,indent=2)+"\n")
    for ds in ("000003","001695","001880"):
        eligible=[r for r in rows if r["ds"]==ds and r["blocks"]>=6]
        print(ds,len(eligible),len({r["animal"] for r in eligible}),sum(r["blocks"] for r in eligible))
