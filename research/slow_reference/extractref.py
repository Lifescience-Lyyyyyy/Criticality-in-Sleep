"""Build field and spike summaries on Colab, using the frozen NREM and unstaged manifests."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
import json, time
import h5py, remfile
import numpy as np
from scipy.signal import periodogram
from survey import source, V
from extract import lfp_chunks, lfp_read
from pairs import read


def nrem(r):
    key = r["asset"]
    url, meta = source("000003", {"asset_id":key})
    assert r["version"] == V["000003"] and r["sha256"] == meta["digest"]["dandi:sha2-256"]
    starts = np.array(r["starts"])
    assert len(starts) == r["blocks"] and np.min(np.diff(starts)) >= 20-1e-7
    out = {k:r[k] for k in ("asset","day","animal","blocks","sha256")}
    with remfile.File(url) as stream, h5py.File(stream,"r") as f:
        e = f["general/extracellular_ephys/electrodes"]
        idx = f["processing/ecephys/LFP/lfp/electrodes"][:]
        refs = np.flatnonzero(e["hilus_reference"][:][idx])
        if len(refs) != 1:
            return dict(out, status="reference_count_"+str(len(refs)))
        ch,t,h,w,chunks = lfp_chunks(f,starts)
        ref = int(e["group_name"].asstr()[idx[ch]].removeprefix("shank"))
        u = f["units"]
        shanks = u["shank"][:].astype(int)
        assert all(f[g].name.endswith("/shank"+str(i)) for i,g in zip(shanks,u["electrode_group"][:]))
        regions = u["region"].asstr()[:]
        ends = np.r_[0,u["spike_times_index"][:]].astype(int)
        raw = u["spike_times"][:]
    out.update(channel=ch,shank=ref,bytes=sum(c.size for c in chunks.values()))
    data = {}
    bins = starts[:,None] + np.arange(501)*.04 - 1e-10
    for area in ("DG","CA3"):
        ids = np.flatnonzero(regions==area)
        x = np.stack([np.diff(np.searchsorted(raw[ends[i]:ends[i+1]],bins),axis=1) for i in ids],axis=2)
        assert x.min()>=0 and x.max()<256 and sha256(x.astype("uint8").tobytes()).hexdigest()==r["arrays"][area]
        data[area] = x.astype("uint8")
        data[area+"_shank"] = shanks[ids]
        out[area] = shanks[ids].tolist()
    lfp = lfp_read(url,ch,t,h,w,chunks)
    f,p = periodogram(lfp.reshape(-1,4,6250).astype(float),fs=1250,window="hann")
    band = p[:,:,(f>=.5)&(f<=4)].sum(2)
    data["relative"] = band/p[:,:,(f>=.5)&(f<=30)].sum(2)
    data["absolute"] = np.log(band)
    assert np.all((data["relative"]>0)&(data["relative"]<1))
    np.savez_compressed(key+".npz",**data)
    return dict(out,status="ok",field_sha=sha256(lfp.tobytes()).hexdigest())


def run(r):
    cache = Path(r["asset"]+".ref")
    if cache.exists():
        return json.loads(cache.read_text())
    for attempt in range(3):
        try:
            if r.get("area")=="explore":
                got = read(dict(r,day="unstaged"))
                assert all(r[k]==got[k] for k in ("hashes","units","starts"))
                row = dict(asset=r["asset"],day="unstaged",animal=r["animal"],sha256=r["sha256"],
                           status="ok",blocks=len(got["starts"]),counts={k:len(v) for k,v in got["units"].items()})
            else:
                row = nrem(r)
            cache.write_text(json.dumps(row))
            return row
        except (AssertionError,KeyError,ValueError):
            raise
        except Exception:
            if attempt==2:
                raise
            time.sleep(3*(attempt+1))


if __name__=="__main__":
    rows = json.load(open("reserved.json"))
    more = [r for r in json.load(open("pairs.json")) if r["area"]=="explore"]
    assert (len(rows),sum(x["blocks"] for x in rows),len(more))==(39,8417,3)
    assert len({r["asset"] for r in rows+more})==42
    result = []
    with ProcessPoolExecutor(4) as pool:
        tasks = {pool.submit(run,r):r["asset"] for r in rows+more}
        for job in as_completed(tasks):
            print(len(result)+1,tasks[job],flush=True)
            result.append(job.result())
    result.sort(key=lambda r:r["asset"])
    ok = [r for r in result if r["status"]=="ok" and r["day"]!="unstaged"]
    assert len({r["animal"] for r in ok})>=5
    print("NREM",len(ok),sum(r["blocks"] for r in ok),sum(r["bytes"] for r in ok))
    Path("reference.json").write_text(json.dumps(result,indent=1)+"\n")
