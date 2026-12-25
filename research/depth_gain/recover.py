"""Recover the archived 40-ms counts and nonoverlapping depth proxies on Colab."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
import time
import h5py
import numpy as np
import pandas as pd
import remfile
from scipy.signal import periodogram
from extract import lfp_chunks, lfp_read
from screen import intervals
from survey import source, V

AREAS=("DG","CA3")


def read(name):
    return json.loads(Path(name+".json").read_text())


def digest(x):
    return sha256(x.tobytes()).hexdigest()


def collect(r):
    uid=r["asset"]
    out=Path(uid+".meta")
    if out.exists():
        return json.loads(out.read_text())
    reserve=next(q for q in read("reserved") if q["asset"]==uid)
    ref=next(q for q in read("reference") if q["asset"]==uid)
    assert r["sha256"]==ref["sha256"]==reserve["sha256"] and r["version"]==V["000003"]
    if ref["status"]!="ok":
        assert ref["status"]=="reference_count_0"
        return [dict(asset=uid,day=r["day"],animal=r["animal"],status=ref["status"])]
    sessions={"rest":reserve["starts"]}
    if r["day"]!="other":
        name={"first":"sources","repeat":"repeat_sources","extra":"extra"}[r["day"]]
        old=next(t for t in read(name) if t.get("asset_id",t.get("asset"))==uid)
        times=old["starts" if name=="extra" else "times"]
        sessions.update({s:times[s] for s in ("NREM","REM")})
    url,m=source("000003",{"asset_id":uid})
    assert m["digest"]["dandi:sha2-256"]==r["sha256"]
    with remfile.File(url) as z,h5py.File(z,"r") as f:
        epochs=intervals(f,"000003")
        t={s:np.rint(np.array(v)*1250).astype(int) for s,v in sessions.items()}
        starts=np.sort(np.concatenate(list(t.values())))
        assert np.min(np.diff(starts))>=25000
        prev={}
        for key,v in t.items():
            all_t=np.rint(np.array(epochs["REM" if key=="REM" else "NREM"])*1250).astype(int)
            assert np.isin(v,all_t).all()
            prev[key]=v[np.isin(v-25000,all_t)]-25000
        clock=np.unique(np.concatenate([starts,*prev.values()]))
        assert np.min(np.diff(clock))>=25000
        ch,loc,h,w,chunks=lfp_chunks(f,clock/1250.)
        assert ch==ref["channel"]
        u=f["units"]
        ids=u["id"][:]
        regions=u["region"].asstr()[:]
        shank=u["shank"][:]
        edges=np.r_[0,u["spike_times_index"][:]].astype(int)
        raw=u["spike_times"][:]
    v=lfp_read(url,ch,loc,h,w,chunks)
    assert digest(v[np.searchsorted(clock,t["rest"])])==ref["field_sha"]
    freq,p=periodogram(v.astype(float).reshape(-1,4,6250),fs=1250,window="hann")
    band=p[:,:,(freq>=.5)&(freq<=4)].sum(2)
    rel=band/p[:,:,(freq>=.5)&(freq<=30)].sum(2)
    assert np.all((rel>0)&(rel<1))
    log=np.log(band)
    units=pd.read_csv("units.csv")
    report=[]
    for key,ts in t.items():
        i=np.searchsorted(clock,ts)
        j=np.searchsorted(clock,prev[key])
        ok=np.isin(ts-25000,prev[key])
        d=np.full((len(ts),2),np.nan)
        d[ok]=np.column_stack((rel[j].mean(1),log[j].mean(1)))
        assert np.array_equal(clock[j]+25000,ts[ok])
        data=dict(rel=rel[i],log=log[i],depth=d)
        row=dict(asset=uid,animal=r["animal"],day=r["day"],state=key,status="ok",blocks=len(i),
                 preceding=len(j),field_sha=digest(v[i]),previous_sha=digest(v[j]),shank=ref["shank"])
        bins=np.array(sessions[key])[:,None]+np.arange(501)*.04-1e-10
        for a in AREAS:
            ix=np.flatnonzero(regions==a)
            table=units[(units.asset==uid)&(units.area==a)]
            assert np.array_equal(ids[ix],table.unit) and np.array_equal(shank[ix],table.shank)
            x=np.stack([np.diff(np.searchsorted(raw[edges[k]:edges[k+1]],bins),axis=1) for k in ix],axis=2)
            assert x.min()>=0 and x.max()<256
            x=x.astype("uint8")
            assert digest(x)==(reserve["arrays"][a] if key=="rest" else r[a+"_"+key])
            data[a]=x[:,:,table.clean.values]
            row[a]=digest(data[a])
        np.savez_compressed(uid+"_"+key+".npz",**data)
        report.append(row)
    out.write_text(json.dumps(report))
    print(uid,len(clock),flush=True)
    return report


def fetch(r):
    for attempt in range(3):
        try:
            return collect(r)
        except OSError:
            if attempt==2:
                raise
            time.sleep(4)


if __name__=="__main__":
    with ProcessPoolExecutor(5) as pool:
        rows=[x for result in pool.map(fetch,read("manifest")) for x in result]
    Path("blocks.json").write_text(json.dumps(rows,indent=1)+"\n")
    good=pd.DataFrame([q for q in rows if q["status"]=="ok"])
    assert len(good)==78 and good.animal.nunique()==7 and good.query("state=='rest'").blocks.sum()==8234
    print(good.groupby("state")[["blocks","preceding"]].sum().to_string())
