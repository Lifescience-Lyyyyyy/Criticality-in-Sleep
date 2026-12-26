"""Recover just the REM field and counts already pinned in the atlas."""
from concurrent.futures import ProcessPoolExecutor
import time

import h5py
import numpy as np
import pandas as pd
import remfile
from unitslope import read, digest, times
from extract import lfp_chunks, lfp_read
from survey import V, source


def recover(r):
    uid = r["asset"]
    t = np.array(times(r))
    assert len(t) == r["blocks"] and np.diff(np.sort(t)).min() >= 20-1e-7
    ref = next(q for q in read("reserved") if q["asset"] == uid)
    url, meta = source("000003", {"asset_id": uid})
    assert ref["version"] == V["000003"] and meta["digest"]["dandi:sha2-256"] == ref["sha256"]
    with remfile.File(url) as z, h5py.File(z, "r") as f:
        ch, loc, h, w, chunks = lfp_chunks(f,t)
        b = f["processing/behavior/brain_states"]
        labels = b["label"].asstr()[:]
        starts, ends = b["start_time"][:], b["stop_time"][:]
        assert all(np.any((starts<=s+.001)&(ends>=s+19.999)&(np.char.upper(labels.astype(str))=="REM")) for s in t)
        paths = [q+"/"+k for q in ("processing/behavior","acquisition","processing/ecephys") if q in f for k in f[q]]
        u = f["units"]
        ids = u["id"][:]
        regions = u["region"].asstr()[:]
        boundaries = np.r_[0,u["spike_times_index"][:]].astype(int)
        spikes = u["spike_times"][:]
    field = lfp_read(url,ch,loc,h,w,chunks)
    assert digest(field) == r["field"]
    units = pd.read_csv("units.csv")
    data = dict(field=field, starts=t)
    bins = t[:,None]+np.arange(501)*.04-1e-10
    for area in ("DG","CA3"):
        ix = np.flatnonzero(regions==area)
        q = units[(units.asset==uid)&(units.area==area)]
        assert np.array_equal(ids[ix],q.unit)
        x = np.stack([np.diff(np.searchsorted(spikes[boundaries[i]:boundaries[i+1]],bins),axis=1)
                      for i in ix[q.clean.values]], axis=2)
        assert x.max()<256 and digest(x.astype("uint8")) == r[area]
        data[area] = x.astype("uint8")
    np.savez_compressed(uid+".npz",**data)
    return dict(asset=uid, animal=r["animal"], blocks=len(t), channel=ch, labels="|".join(sorted(set(labels))),
                paths="|".join(sorted(paths)), field=r["field"], DG=r["DG"], CA3=r["CA3"])


def fetch(r):
    for i in range(3):
        try:
            return recover(r)
        except OSError:
            if i == 2:
                raise
            time.sleep(4)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        t = pd.DataFrame(pool.map(fetch,[q for q in read("verified") if q["state"]=="REM"]))
    assert t.asset.nunique() == 20 and t.blocks.sum() == 505 and t.animal.nunique() == 7
    print(t.labels.unique(),t.paths.unique())
    t.to_csv("recovered.csv",index=False)
