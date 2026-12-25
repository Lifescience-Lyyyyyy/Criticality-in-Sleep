"""Use the original session choices and inspect the authors' scores before any contrasts."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import h5py
import numpy as np
import remfile
from survey import source
from fetch import STATES


def annotation(item):
    day,r = item
    url,meta = source("000003",r)
    assert meta["digest"]["dandi:sha2-256"]==r["sha256"]
    with remfile.File(url) as remote,h5py.File(remote,"r") as f:
        b = f["processing/behavior/brain_states"]
        labels = b["label"].asstr()[:]
        lo,hi = b["start_time"][:],b["stop_time"][:]
        g = f["processing/ecephys/LFP/lfp"]
        lfp = g["data"]
        flag = f["general/extracellular_ephys/electrodes/hilus_reference"][:]
        refs = np.flatnonzero(flag[g["electrodes"][:]])
        fs = g["starting_time"].attrs["rate"]
        start = g["starting_time"][()]
        events = f.get("processing/ecephys/dentate_spikes/peak_time")
        peaks = events[:] if events is not None else None
        info = dict(day=day,animal=r["subject"],asset_id=r["asset_id"],sha256=r["sha256"],m=r["m"],
                    refs=refs.tolist(),fs=float(fs),start=float(start),shape=lfp.shape,chunks=lfp.chunks,
                    dtype=str(lfp.dtype),compression=lfp.compression,shuffle=lfp.shuffle,
                    fletcher=lfp.fletcher32,epochs=list(zip(lo.tolist(),hi.tolist(),labels)),blocks=[])
        for s in STATES:
            for t in r["times"][s]:
                ok = np.flatnonzero((labels==s.lower())&(lo<=t)&(hi>=t+20))
                assert len(ok)==1
                i = int(ok[0])
                awake = labels=="awake"
                def nearest(msk):
                    return float(np.minimum(abs(hi[msk]-t),abs(lo[msk]-t-20)).min()) if msk.any() else None
                short = awake & ((hi-lo)<=15) & (hi>lo)
                info["blocks"].append(dict(state=s,t=t,bout=i,offset=t-lo[i],edge=min(t-lo[i],hi[i]-t-20),
                                          wake=nearest(awake),short_wake=nearest(short),
                                          ds=int(((peaks>=t)&(peaks<t+20)).sum()) if peaks is not None else None))
        print(day,r["subject"],len(refs),lfp.chunks,lfp.dtype,lfp.compression,lfp.shuffle,lfp.fletcher32,
              len(r["times"]["REM"]),int(short.sum()),flush=True)
        return info


if __name__=="__main__":
    tasks = [(d,r) for d,name in [("first","sources"),("repeat","repeat_sources")]
             for r in json.load(open(name+".json")) if r["ds"]=="000003"]
    with ThreadPoolExecutor(5) as pool:
        sessions = list(pool.map(annotation,tasks))
    assert len(sessions)==14 and len({r["animal"] for r in sessions})==7
    Path("annotations.json").write_text(json.dumps(sessions,allow_nan=False)+"\n")
