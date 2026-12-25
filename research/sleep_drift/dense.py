"""Find uninterrupted, matched 120 s runs and author-scored dentate spikes."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import h5py
import numpy as np
import remfile

from fetch import AREAS, STATES
from screen import intervals, source


def runs(starts):
    out = []
    for t in sorted(starts):
        if (not out or t>=out[-1]+120) and all(t+i*20 in starts for i in range(6)):
            out.append(t)
    return out


def extract(item):
    day,r = item
    animal = r["subject"]
    url,meta = source("000003",r)
    assert meta["digest"]["dandi:sha2-256"]==r["sha256"]
    with remfile.File(url) as remote,h5py.File(remote,"r") as f:
        starts = intervals(f,"000003")
        b = f["processing/behavior/brain_states"]
        lo,hi = b["start_time"][:],b["stop_time"][:]
        label = np.char.upper(b["label"].asstr()[:].astype(str))
        peaks = f["processing/ecephys/dentate_spikes/peak_time"][:]
        u = f["units"]
        ids = list(map(str,u["id"][:]))
        edges = np.r_[0,u["spike_times_index"][:]].astype(int)
        raw = u["spike_times"][:]
    candidates = {s:runs([t for t in starts[s]]) for s in STATES}
    n = min(5,*(len(v) for v in candidates.values()))
    trains = {i:raw[a:b] for i,a,b in zip(ids,edges,edges[1:])}
    out = dict(day=day,animal=animal,asset=r["asset_id"],n=n,m=r["m"])
    arrays = {}
    for s in STATES:
        t = np.array(candidates[s])[np.linspace(0,len(candidates[s])-1,n).round().astype(int)]
        out[s] = t.tolist()
        if not n:
            continue
        assert all(np.sum((label==s)&(lo<=x)&(hi>=x+120))==1 for x in t)
        bins = t[:,None]+np.arange(3001)*.04-1.e-10
        for a in AREAS:
            x = np.stack([np.diff(np.searchsorted(trains[i],bins),axis=1) for i in r["ids"][a]],axis=2)
            assert x.min()>=0 and x.max()<256
            arrays[a+"_"+s] = x.reshape(n*6,500,-1).astype("uint8")
    # At a tie use [peak-100 ms, peak+100 ms).
    mask = []
    for t in r["times"]["NREM"]:
        pt = peaks[(peaks>=t-.1)&(peaks<t+20.1)]
        d = t+(.5+np.arange(500))[:,None]*.04-pt
        mask.append(((d>=-.1-1.e-9)&(d<.1-1.e-9)).any(1))
    out["removed"] = float(np.mean(mask))
    np.savez_compressed("dense_"+day+"_"+animal+".npz",mask=mask,**arrays)
    print(day,animal,n,round(out["removed"],3),flush=True)
    return out


if __name__=="__main__":
    tasks = [(d,r) for d,name in [("first","sources"),("repeat","repeat_sources")]
             for r in json.load(open(name+".json")) if r["ds"]=="000003"]
    with ThreadPoolExecutor(4) as pool:
        result = list(pool.map(extract,tasks))
    assert len(result)==14
    Path("continuous.json").write_text(json.dumps(result,allow_nan=False)+"\n")
