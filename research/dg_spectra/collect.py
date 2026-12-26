"""Select disjoint blocks for tests with and without cross-shank references."""
import json,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import remfile,h5py
from fresh import access,read,intervals,spaced,clean,counts,digest,lfp_chunks,lfp_read

old={q["asset"]:q for q in read("fresh") if q["reason"]=="pass"}
prior={q["asset"]:q for q in read("verified_transfer") if q["reason"]=="pass" and q["group"]!="external"}
groups={q["animal"]:q["group"] for q in old.values()}
groups["YutaMouse45"]="single"


def one(r):
    k=r["asset"]
    url=access(r)
    group=groups[r["animal"]]
    out=dict(asset=k,sha256=r["sha256"],animal=r["animal"],group=group,extra=k not in old)
    prev=[s[k] for s in (prior,old) if k in s]
    exclude=np.array([a for q in prev for t in q["times"] for a in t])
    with remfile.File(url) as z,h5py.File(z,"r") as f:
        out["date"]=f["session_start_time"].asstr()[()][:10]
        known=intervals(f,"000003")
        slots=[[t for t in sorted(known[s]) if np.all(abs(exclude-t)>=20-1e-7)] for s in ("WAKE","NREM")]
        out["available"]=list(map(len,slots))
        if min(out["available"])<40:return dict(out,reason="short")
        t=np.array([spaced(s,40) for s in slots])
        assert np.diff(np.sort(np.r_[t.ravel(),exclude])).min()>=20-1e-7
        u=f["units"]
        ids=u["id"][:]
        h=u["shank"][:].astype(int)
        region=u["region"].asstr()[:]
        edges=np.r_[0,u["spike_times_index"][:]]
        raw=u["spike_times"][:]
        if k in old:
            b=old[k]
            assert b["sha256"]==r["sha256"] and b["date"]==out["date"]
            ix=np.flatnonzero(np.isin(ids,b["unit"]))
            assert np.array_equal(ids[ix],b["unit"]) and np.array_equal(h[ix],b["shank"])
            assert digest(counts(raw,edges,ix,np.array(b["times"])))==b["DG"]
        else:
            use=np.flatnonzero(region=="DG")
            w=np.unique(np.diff(np.r_[0,u["electrodes_index"][:]])[use])
            assert len(w)==1 and w[0] in (8,10)
            ix,m=clean(u,use,edges,raw,int(w[0]))
            out.update(templates=m,removed=len(use)-len(ix))
        if len(ix)<6 or (group!="single" and len(set(h[ix]))<2):return dict(out,reason="units")
        assert np.all(region[ix]=="DG")
        out.update(unit=ids[ix].astype(int).tolist(),shank=h[ix].tolist(),times=t.tolist())
        x=counts(raw,edges,ix,t)
        args=lfp_chunks(f,t.ravel())
    field=lfp_read(url,*args).reshape(2,40,-1)
    np.savez_compressed(k+".npz",DG=x,field=field)
    return dict(out,reason="pass",DG=digest(x),field=digest(field))


def fetch(r):
    cache=Path(r["asset"]+".spec")
    if cache.exists():return json.loads(cache.read_text())
    for i in range(3):
        try:
            q=one(r)
            cache.write_text(json.dumps(q))
            print(q["group"],q["animal"],q["date"],q["reason"],flush=True)
            return q
        except (OSError,TimeoutError):
            if i==2:raise
            time.sleep(3)


if __name__=="__main__":
    todo=[q for q in read("coverage") if q["ds"]=="000003" and q["hilus"]==1
          and q["counts"].get("DG",0)>=6 and (q["shanks"]>=2 or q["animal"]=="YutaMouse45")]
    todo.extend(q for q in prior.values() if q["group"]=="train")
    assert len(todo)==len({r["asset"] for r in todo})
    assert set(old)<={r["asset"] for r in todo} and {r["animal"] for r in todo}==set(groups)
    with ThreadPoolExecutor(6) as pool:
        rows=list(pool.map(fetch,todo))
    for g in sorted(set(groups.values())):
        v=[r for r in rows if r["group"]==g and r["reason"]=="pass"]
        n=len({q["animal"] for q in v})
        print(g,n,len(v),sum(q["extra"] for q in v))
        if g in ("train","test"):assert n>=5
    Path("cohort.json").write_text(json.dumps(rows,indent=1)+"\n")
