"""Recover the fixed DG and CA3 windows in Colab, leaving spike trains on the server."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import h5py
import remfile
import numpy as np
from prepare import covariances
from survey import source, V

AREAS = ("DG","CA3")
STATES = ("NREM","REM")


def fetch(item):
    day, r, ref = item
    subject = r["subject"]
    url, meta = source(r["ds"],r)
    assert V["000003"] == r["version"] and meta["digest"]["dandi:sha2-256"] == r["sha256"]
    with remfile.File(url) as stream, h5py.File(stream,"r") as f:
        u = f["units"]
        ids = list(map(str,u["id"][:]))
        membership = dict(zip(ids,u["region"].asstr()[:]))
        edges = np.r_[0,u["spike_times_index"][:]].astype(int)
        spikes = u["spike_times"][:]
    trains = {i:spikes[l:h] for i,l,h in zip(ids,edges,edges[1:])}
    assert len(trains)==len(ids) and edges[-1]==len(spikes)
    assert min(len(r["ids"][a]) for a in AREAS)==r["m"]
    n = r["blocks_used"]
    assert np.min(np.diff(np.sort(np.concatenate([r["times"][s] for s in STATES]))))>=20-1e-7
    errors = []
    arrays = {}
    for a in AREAS:
        units = r["ids"][a]
        assert len(set(units))==len(units) and all(membership[k]==a for k in units)
        for s in STATES:
            t = np.array(r["times"][s])[:,None] + np.arange(4001)*.005 - 1.e-10
            counts = np.stack([np.diff(np.searchsorted(trains[i],t),axis=1) for i in units],axis=2)
            assert counts.shape == (n,4000,len(units)) and counts.min()>=0 and counts.max()<256
            x = counts.reshape(n,500,8,-1).sum(2).astype(float)
            cov, _ = covariances(x,r["m"])
            old = ref["_".join((subject,a,s,"matched"))]
            err = np.max(abs(cov[1:]/cov[0]*(1-1/(n*500))-old["gamma"]))
            assert err < 1.e-9, (subject,a,s,err)
            errors.append(err)
            arrays[a+"_"+s] = counts.astype("uint8")
    np.savez_compressed(day+"_"+subject+".npz",**arrays)
    return dict(day=day,animal=subject,m=r["m"],blocks=n,asset=r["asset_id"],sha256=r["sha256"],
                units=[len(r["ids"][a]) for a in AREAS],error=max(errors))


if __name__=="__main__":
    todo = []
    for day,manifest,curves in [("first","sources","pair"),("repeat","repeat_sources","repeat")]:
        ref = {x["id"]:x for x in json.load(open(curves+".json"))}
        for r in json.load(open(manifest+".json")):
            if r["ds"]=="000003":
                todo.append((day,r,ref))
    assert len(set(r["subject"] for _,r,_ in todo))==7 and len(set(r["asset_id"] for _,r,_ in todo))==14
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(fetch,todo))
    print(len(rows),"sessions; maximum ten-lag error",max(x["error"] for x in rows))
    Path("sessions.json").write_text(json.dumps(rows,indent=2)+"\n")
