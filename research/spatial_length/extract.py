"""Audit unit identities before computing any spatial response. Run in Colab."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json
import time
import h5py
import numpy as np
import pandas as pd
import remfile
from survey import source, V
from prepare import covariances
from fetch import AREAS, STATES


def read(name):
    return json.loads(Path(name+".json").read_text())


def overlap(a,b):
    if len(a)>len(b):
        a,b=b,a
    def count(x):
        return np.count_nonzero(np.searchsorted(b,x+.00020001)>np.searchsorted(b,x-.00020001))
    subset=a[np.linspace(0,len(a)-1,min(2048,len(a)),dtype=int)]
    n=count(subset)
    if n>=.1*len(subset) and len(a)>len(subset):
        return count(a),len(a)
    return n,len(subset)


def templates(u,edges,ids):
    assert np.array_equal(edges[1:],u["waveforms_index_index"][:])
    assert np.all(np.diff(np.r_[0,u["electrodes_index"][:]])==8)
    assert np.array_equal(u["waveforms_index"][:],8*np.arange(1,edges[-1]+1))
    w=u["waveforms"]
    assert w.shape==(8*edges[-1],32)
    out={}
    for i in ids:
        n=min(96,edges[i+1]-edges[i])
        lo=(edges[i]+edges[i+1]-n)//2
        y=w[8*lo:8*(lo+n)].reshape(-1,8,32).astype(float)
        peak=np.abs(y).max((1,2))
        good=y[(peak>0)&(peak<=20000)]
        if len(good)<20:
            continue
        t=np.median(good,axis=0)
        t-=t.mean(1,keepdims=True)
        if np.linalg.norm(t)>0:
            out[i]=t.ravel()/np.linalg.norm(t)
    return out


def extract(r):
    uid=r["asset"]
    meta=Path(uid+".meta")
    if meta.exists():
        return json.loads(meta.read_text())
    url,m=source("000003",{"asset_id":uid})
    assert m["digest"]["dandi:sha2-256"]==r["sha256"]
    with remfile.File(url) as z,h5py.File(z,"r") as f:
        desc=f["general/devices/probe"].attrs["description"]
        assert "8 shanks 200 um apart" in desc,desc
        u=f["units"]
        h=u["shank"][:].astype(int)
        ids=u["id"][:].astype(int)
        region=u["region"].asstr()[:]
        assert len(np.unique(ids))==len(ids) and h.min()>=1 and h.max()<=8
        edges=np.r_[0,u["spike_times_index"][:]].astype(int)
        raw=u["spike_times"][:]
        assert edges[-1]==len(raw) and np.all(np.diff(edges)>0)
        electrodes=u["electrodes"][:].reshape(-1,8)
        g=f.get("processing/ecephys/zero_lag_synchrony")
        zero=set() if g is None else {tuple(sorted(p)) for p in zip(g["unit_1"][:],g["unit_2"][:])}
        use=np.flatnonzero(np.isin(region,AREAS))
        tpl=templates(u,edges,use)
    spike={i:raw[edges[i]:edges[i+1]] for i in use}
    assert all(np.diff(s).min()>=0 for s in spike.values() if len(s)>1)
    record={k:r[k] for k in ("asset","animal","day","m","blocks","sha256")}
    record.update(probe=desc,version=V["000003"],zero_table=g is not None)
    pairs=[]
    arrays={}
    units=[]
    for a in AREAS:
        ix=np.flatnonzero(region==a)
        if "ids" in r:
            assert set(map(str,ids[ix]))==set(r["ids"][a])
            ix=[int(np.flatnonzero(ids==int(k))[0]) for k in r["ids"][a]]
        flags={"clean":set(),"strict":set()}
        for i,j in combinations(ix,2):
            same=h[i]==h[j]
            assert not same or np.array_equal(electrodes[i],electrodes[j])
            cos=float(tpl[i]@tpl[j]) if same and i in tpl and j in tpl else np.nan
            hits,n=overlap(spike[i],spike[j])
            label=tuple(sorted((ids[i],ids[j]))) in zero
            suspect=(hits>=20 and hits>=.2*n) or cos>=.95
            stringent=suspect or label or cos>=.90
            drop=min([i,j],key=lambda k:(len(spike[k]),-ids[k]))
            if suspect:
                flags["clean"].add(drop)
            if stringent:
                flags["strict"].add(drop)
            pairs.append(dict(asset=uid,area=a,i=int(ids[i]),j=int(ids[j]),pitch=int(abs(h[i]-h[j])),
                              hits=int(hits),tested=int(n),cosine=cos,zero=bool(label),suspect=bool(suspect),
                              stringent=bool(stringent),lower=int(ids[drop])))
        for i in ix:
            units.append(dict(asset=uid,area=a,unit=int(ids[i]),shank=int(h[i]),template=i in tpl,
                              clean=i not in flags["clean"],strict=i in tpl and i not in flags["strict"]))
        for s in r['starts']:
            t=np.array(r["starts"][s])[:,None]+np.arange(501)*.04-1e-10
            x=np.stack([np.diff(np.searchsorted(spike[i],t),axis=1) for i in ix],axis=2)
            assert x.shape==(r["blocks"],500,len(ix)) and x.max()<256
            key=a+"_"+s
            arrays[key]=x.astype("uint8")
            digest=sha256(arrays[key].tobytes()).hexdigest()
            record[key]=digest
            if "ids" in r:
                c,_=covariances(x.astype(float),r["m"])
                assert np.allclose(c[1:]/c[0]*(1-1/(500*len(t))),r["ref"][key],rtol=0,atol=1e-9)
            else:
                assert digest==r["arrays"][key]
    np.savez_compressed(uid+".npz",**arrays)
    result=[record,units,pairs]
    meta.write_text(json.dumps(result))
    print(r["day"],r["animal"],len(tpl),len(use),flush=True)
    return result


def recover(r):
    for attempt in range(3):
        try:
            return extract(r)
        except (OSError,TimeoutError) as e:
            if attempt==2:
                raise
            print(r["asset"],type(e).__name__,flush=True)
            time.sleep(4)


if __name__=="__main__":
    rows=read("sessions")+read("extra")
    for base,file in [("sources","pair"),("repeat_sources","repeat")]:
        ref={r["id"]:r["gamma"] for r in read(file)}
        for t in read(base):
            if t["ds"]!="000003":
                continue
            r=next(r for r in rows if r["asset"]==t["asset_id"])
            assert t["sha256"]==r["sha256"] and t["version"]==V["000003"]
            r.update(ids=t["ids"],starts=t["times"],ref={a+"_"+s:ref["_".join((r["animal"],a,s,"matched"))]
                                                         for a in AREAS for s in STATES})
    assert len({r["asset"] for r in rows})==21
    for r in read("reserved"):
        if r["day"]=="other":
            rows.append(dict(r,starts={"NREM":r["starts"]},arrays={a+"_NREM":r["arrays"][a] for a in AREAS}))
    assert len({r["asset"] for r in rows})==39
    with ProcessPoolExecutor(6) as pool:
        out=list(pool.map(recover,rows))
    Path("manifest.json").write_text(json.dumps([v[0] for v in out],indent=2)+"\n")
    for i,key in [(1,"units"),(2,"qc")]:
        pd.DataFrame([row for v in out for row in v[i]]).to_csv(key+".csv",index=False)
