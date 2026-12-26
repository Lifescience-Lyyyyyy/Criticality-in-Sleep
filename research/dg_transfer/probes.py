"""Audit the two probe layouts and three-state eligibility before any outcomes."""
from segments import read
from survey import source
from pathlib import Path
import numpy as np,remfile,h5py,json
from concurrent.futures import ThreadPoolExecutor


def eligible(r):
    if r["ds"]=="000003":
        return (r["hilus"]==1 and r["shanks"]>=2 and r["counts"]["DG"]>=6
                and min(r["blocks"].values())>=12)
    return set(r["blocks"])=={"WAKE","NREM","REM"} and set(r["counts"])=={"RSC","CA1","CA3"}


def access(r):
    url,meta=source(r["ds"],{"asset_id":r["asset"]})
    assert meta["digest"]["dandi:sha2-256"]==r["sha256"]
    return url


def layout(r):
    with remfile.File(access(r)) as z,h5py.File(z,'r') as f:
        u=f["units"]
        ids=u['region'].asstr()[:]=="DG"
        n=np.diff(np.r_[0,u["electrodes_index"][:]]).astype(int)
        w=u["waveforms_index"][:]
        g=f["processing/ecephys/LFP/lfp/data"]
        return dict(asset=r['asset'],animal=r['animal'],contacts=np.unique(n[ids]).tolist(),
                    counts=np.unique(np.diff(np.r_[0,w])).tolist(),template=list(u["waveforms"].shape),
                    max_shank=int(u["shank"][:][ids].max()),chunks=g.chunks,
                    equal=bool(np.array_equal(u["spike_times_index"][:],u["waveforms_index_index"][:])))


if __name__=="__main__":
    pool=[r for r in read("coverage") if eligible(r)]
    with ThreadPoolExecutor(5) as p:
        rows=list(p.map(layout,[r for r in pool if r["ds"]=="000003"]))
    for r in rows:print(*[v for k,v in r.items() if k!='asset'])
    print(len(rows),len(pool))
    Path('layout.json').write_text(json.dumps(rows,indent=1)+'\n')
