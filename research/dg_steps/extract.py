"""Fetch selected NWB columns, cached only for the duration of the Colab run."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import hashlib, json, zlib
import h5py
import numpy as np
import remfile, requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from screen import intervals
from survey import V, source
from plan import spaced


def lfp_chunks(f,starts):
    g = f["processing/ecephys/LFP/lfp"]
    ch, = np.flatnonzero(f["general/extracellular_ephys/electrodes/hilus_reference"][:][g["electrodes"][:]])
    fs = int(g["starting_time"].attrs["rate"])
    d = g["data"]
    assert fs==1250 and d.dtype=="<i2" and d.compression=="gzip" and not d.shuffle and not d.fletcher32
    t = np.rint((np.array(starts)-float(g["starting_time"][()]))*fs).astype(int)
    assert t.min()>=0 and t.max()+20*fs<=len(d)
    h,w = d.chunks
    assert h>=20*fs
    ids = sorted({p//h for x in t for p in (x,x+20*fs-1)})
    chunks = {k:d.id.get_chunk_info_by_coord((k*h,int(ch))) for k in ids}
    return int(ch),t,h,w,chunks


def lfp_read(url,ch,t,h,w,chunks):
    # Use the verified compressed-chunk range method of sleep_drift/lfp.py.
    waves = {}
    with requests.Session() as http:
        http.mount("https://",HTTPAdapter(max_retries=Retry(total=3,backoff_factor=.6,status_forcelist=[429,500,502,503,504])))
        for k,part in chunks.items():
            assert part.filter_mask==0
            a = part.byte_offset
            interval = f"{a}-{a+part.size-1}"
            with http.get(url,headers={"Range":"bytes="+interval},timeout=100,stream=True) as resp:
                assert resp.status_code==206 and resp.headers["Content-Range"].startswith("bytes "+interval+"/")
                waves[k] = np.frombuffer(zlib.decompress(resp.content),dtype="<i2").reshape(h,w)[:,ch%w].copy()
    out = []
    for start in t:
        j,i = divmod(start,h)
        v = waves[j][i:i+25000]
        if len(v)<25000:
            v = np.r_[v,waves[j+1][:25000-len(v)]]
        out.append(v)
    x = np.stack(out)
    assert x.shape==(len(t),25000) and np.min(x.std(1))>0
    assert x.max()<32767 and x.min()>-32768
    return x

def external_times(f,ds):
    modern = ds=="001695"
    name = "intervals/SleepStates" if modern else "processing/behavior/SleepStates"
    if name not in f:
        return [],0
    t = f[name]
    labels = t["state" if modern else "label"].asstr()[:]
    use = labels==("NREM" if modern else "Non-REM")
    pulses = f.get("acquisition/pulses")
    if pulses is not None:
        a,z = pulses["start_time"][:],pulses["stop_time"][:]
    times = []
    removed = 0
    for l,h in zip(t["start_time"][:][use],t["stop_time"][:][use]):
        for x in np.arange(l+1,h-21+1.e-6,20):
            if pulses is not None and np.any((a<x+25)&(z>x-5)):
                removed += 1
            else:
                times.append(float(x))
    return sorted(times),removed


def get(item):
    area,r = item
    ds,uid = r["ds"],r["asset_id"]
    file = Path(uid+".npz")
    note = Path(uid+".meta")
    if note.exists() and file.exists():
        return json.loads(note.read_text())
    url,meta = source(ds,r)
    r.setdefault("sha256",meta["digest"]["dandi:sha2-256"])
    assert r["version"]==V[ds] and r["sha256"]==meta["digest"]["dandi:sha2-256"]
    with remfile.File(url) as remote,h5py.File(remote,"r") as f:
        field = "region"
        removed = 0
        if ds in ("001695","001880"):
            b,removed = external_times(f,ds)
            field = "cell_area" if ds=="001695" else "location"
            r["subject"] = f["general/subject/subject_id"].asstr()[()]
            if "units/"+field not in f or len(b)<6:
                return dict(ds=ds,animal=r["subject"],asset=uid,area=area,eligible=False,n=len(b),removed=removed,sha256=r["sha256"])
        else:
            b = intervals(f,ds)["NREM"]
            assert len(b)==r["n"]
        key = r.get("label",area)
        times = spaced(b,30)
        if area=="DG":
            times = [v+i*20 for v in r["chosen"] for i in range(6)]
            assert all(t in b for t in times)
            chunks = lfp_chunks(f,times)
        assert np.min(np.diff(times))>=20-1e-8
        u = f["units"]
        ids = np.flatnonzero(u[field].asstr()[:]==key)
        names = u["id"][:][ids]
        if len(ids)<10:
            return dict(ds=ds,animal=r["subject"],asset=uid,area=area,eligible=False,n=len(b),removed=removed,sha256=r["sha256"],units=len(ids))
        assert len(set(names))==len(ids)
        if "units" in r:
            assert len(ids)==r["units"][key]
        ix = np.r_[0,u["spike_times_index"][:]].astype(int)
        raw = u["spike_times"][:]
        assert len(raw)==ix[-1] and all(np.all(np.diff(raw[ix[i]:ix[i+1]])>=0) for i in ids)
    dt = .04 if area=="DG" else .005
    edges = np.array(times)[:,None]+np.arange(round(20/dt)+1)*dt-1e-10
    y = np.stack([np.diff(np.searchsorted(raw[ix[i]:ix[i+1]],edges),axis=1) for i in ids],axis=2)
    assert y.min()>=0 and y.max()<256 and y.sum()>0
    x = dict(counts=y.astype(np.uint8))
    info = dict(ds=ds,asset=uid,eligible=True,n=len(b),removed=removed,area=area,day=r.get("day",r.get("group")),animal=r["subject"],
                starts=times,units=list(map(str,names)),spikes=int(y.sum()),sha256=r["sha256"])
    if area=="DG":
        x["lfp"] = lfp_read(url,*chunks)
        info["reference"] = chunks[0]
    info["arrays"] = {k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in x.items()}
    np.savez_compressed(file,**x)
    note.write_text(json.dumps(info))
    print(area,r["subject"],info["day"],y.shape,flush=True)
    return info


if __name__=="__main__":
    plan = json.load(open("plan.json"))
    tasks = [(area,r) for area in plan for r in plan[area]]
    with ProcessPoolExecutor(5) as pool:
        rows = list(pool.map(get,tasks,chunksize=1))
    assert len(rows)==len({r["asset"] for r in rows})
    Path("selected.json").write_text(json.dumps(rows,allow_nan=False)+"\n")
