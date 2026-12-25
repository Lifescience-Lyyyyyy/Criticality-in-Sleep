"""Read only the locked 20-s intervals. Keep all time series on Colab."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
import json
import h5py
import numpy as np
import pandas as pd
import remfile
from scipy.signal import butter,sosfiltfilt
from recover import AREAS,read,digest
from extract import lfp_chunks,lfp_read
from survey import source,V


def envelope(v):
    # Matched 200-ms bins. Use only the central 16 s for field timing.
    def power(hi):
        filt=butter(3,[.5,hi],fs=1250,btype="bandpass",output="sos")
        y=sosfiltfilt(filt,v,axis=1,padlen=2500)
        return (y*y).reshape(len(y),100,250).mean(2)
    slow=power(4)
    total=power(30)
    assert np.all(slow>0) and np.all(total>0)
    return -np.log(slow),-np.log(slow/total)


def recover(r):
    uid=r["asset"]
    cache=Path(uid+".done")
    if cache.exists():
        return json.loads(cache.read_text())
    ref=next(q for q in read("reference") if q["asset"]==uid)
    rest=next(q for q in read("reserved") if q["asset"]==uid)
    assert r["version"]==V["000003"] and r["sha256"]==ref["sha256"]==rest["sha256"]
    if ref["status"]!="ok":
        assert ref["status"]=="reference_count_0"
        return []
    stamps={"rest":rest["starts"]}
    if r["day"]!="other":
        name={"first":"sources","repeat":"repeat_sources","extra":"extra"}[r["day"]]
        t=next(t for t in read(name) if t.get("asset_id",t.get("asset"))==uid)
        for s in ("NREM","REM"):
            stamps[s]=t["starts" if name=="extra" else "times"][s]
    all_t=np.concatenate(list(stamps.values()))
    assert np.diff(np.sort(all_t)).min()>=20-1e-7
    url,m=source("000003",{"asset_id":uid})
    assert m["digest"]["dandi:sha2-256"]==r["sha256"]
    with remfile.File(url) as z,h5py.File(z,"r") as f:
        ch,loc,h,w,chunks=lfp_chunks(f,all_t)
        assert ch==ref["channel"]
        u=f["units"]
        ids=u["id"][:]
        regions=u["region"].asstr()[:]
        shank=u["shank"][:]
        edges=np.r_[0,u["spike_times_index"][:]].astype(int)
        raw=u["spike_times"][:]
    v=lfp_read(url,ch,loc,h,w,chunks)
    table=pd.read_csv("units.csv")
    pos=0
    rows=[]
    for s,t in stamps.items():
        b=next(a for a in read("blocks") if a["asset"]==uid and a["state"]==s)
        field=v[pos:pos+len(t)]
        pos+=len(t)
        assert digest(field)==b["field_sha"] and len(t)==b["blocks"]
        abslog,ratio=envelope(field)
        data=dict(abslog=abslog,ratio=ratio)
        row=dict(asset=uid,animal=r["animal"],day=r["day"],key=s,state="REM" if s=="REM" else "NREM",
                 sample=("other" if r["day"]=="other" else "reserve") if s=="rest" else "paired",
                 blocks=len(t),field=digest(field),envelope=digest(abslog),ratio=digest(ratio))
        bins=np.array(t)[:,None]+np.arange(501)*.04-1e-10
        for a in AREAS:
            ix=np.flatnonzero(regions==a)
            q=table[(table.asset==uid)&(table.area==a)]
            assert np.array_equal(ids[ix],q.unit) and np.array_equal(shank[ix],q.shank)
            x=np.stack([np.diff(np.searchsorted(raw[edges[i]:edges[i+1]],bins),axis=1) for i in ix],axis=2)
            assert x.min()>=0 and x.max()<256
            clean=x[:,:,q.clean.values].astype("uint8")
            assert digest(clean)==b[a]
            data[a]=clean
            row[a]=b[a]
            row[a+"_n"]=clean.shape[-1]
        row["m"]=min(row[a+"_n"] for a in AREAS)
        np.savez_compressed(uid+"_"+s+".npz",**data)
        rows.append(row)
    cache.write_text(json.dumps(rows))
    print(uid,pos,flush=True)
    return rows


def fetch(r):
    for attempt in range(3):
        try:
            return recover(r)
        except OSError:
            if attempt==2:
                raise
            time.sleep(4)


if __name__=="__main__":
    with ProcessPoolExecutor(5) as pool:
        rows=[x for out in pool.map(fetch,read("manifest")) for x in out]
    t=pd.DataFrame(rows)
    assert len(t)==78 and t.asset.nunique()==38 and t.animal.nunique()==7 and t.blocks.sum()==9244
    print(t.groupby(["sample","state"]).blocks.sum().to_dict())
    Path("verified.json").write_text(json.dumps(rows,indent=1)+"\n")
