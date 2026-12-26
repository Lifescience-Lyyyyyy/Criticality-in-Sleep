"""Retrieve non-overlapping wake and NREM blocks in Colab only."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,time
import numpy as np
import remfile,h5py
from gather import clean,access,read,digest,intervals,spaced,lfp_chunks,lfp_read


def counts(raw,edges,ix,t):
    grid=t[...,None]+np.arange(501)*.04-1e-10
    a=np.stack([np.diff(np.searchsorted(raw[edges[i]:edges[i+1]],grid),axis=-1) for i in ix],axis=-1)
    assert 0<=a.min()<=a.max()<256
    return a.astype("uint8")


def one(r):
    key=r["asset"]
    url=access(r)
    result={k:r[k] for k in ["asset","animal","group","sha256"]}
    prev=np.array(r.get('times',[[],[]]))
    with remfile.File(url) as z,h5py.File(z,'r') as f:
        date=f["session_start_time"].asstr()[()][:10]
        assert date==r.get("date",date)
        result.update(date=date)
        known=intervals(f,"000003")
        slots=[]
        for j,s in enumerate(["WAKE","NREM"]):
            assert np.isin(prev[j],known[s]).all()
            slots.append([x for x in sorted(known[s]) if np.all(abs(prev-x)>=20-1e-7)])
        n=min(40,*map(len,slots))
        result.update(available=list(map(len,slots)),blocks=n)
        if n<24:return dict(result,reason='short')
        t=np.array([spaced(s,n) for s in slots])
        assert np.diff(np.sort(t.ravel())).min()>=20-1e-7
        u=f["units"]
        ids=u["id"][:]
        h=u['shank'][:].astype(int)
        reg=u["region"].asstr()[:]
        edges=np.r_[0,u["spike_times_index"][:]].astype(int)
        raw=u["spike_times"][:]
        if r["group"]=="challenge":
            use=np.flatnonzero(reg=="DG")
            widths=np.unique(np.diff(np.r_[0,u["electrodes_index"][:]])[use])
            assert len(widths)==1 and widths[0] in (8,10)
            ix,k=clean(u,use,edges,raw,int(widths[0]))
            result.update(templates=k,removed=len(use)-len(ix))
        else:
            ix=np.flatnonzero(np.isin(ids,r['units']['DG']))
            assert np.array_equal(ids[ix],r['units']['DG']) and np.array_equal(h[ix],r['shank'])
            assert digest(counts(raw,edges,ix,prev))==r["hash"]["DG"]
        if len(ix)<6 or len(set(h[ix]))<2:return dict(result,reason='units')
        assert np.all(reg[ix]=="DG")
        result.update(unit=ids[ix].astype(int).tolist(),shank=h[ix].tolist(),times=t.tolist())
        a=counts(raw,edges,ix,t)
        args=lfp_chunks(f,t.ravel())
    field=lfp_read(url,*args).reshape(2,n,-1)
    np.savez_compressed(key+'.npz',DG=a,field=field)
    return dict(result,reason="pass",DG=digest(a),field=digest(field))


def fetch(r):
    cache=Path(r["asset"]+".fresh")
    if cache.exists():return json.loads(cache.read_text())
    for i in range(3):
        try:
            q=one(r)
            cache.write_text(json.dumps(q))
            print(q["group"],q["animal"],q["date"],q["blocks"],q["reason"],flush=True)
            return q
        except (OSError,TimeoutError):
            if i==2:raise
            time.sleep(3)


if __name__=="__main__":
    roster=[v for v in read("verified_transfer") if v["group"]!="external" and v["reason"]=="pass"]
    extra=[q for q in read("coverage") if q["ds"]=="000003" and q["animal"] not in {v["animal"] for v in roster}
           and q["counts"].get("DG",0)>=6 and q["shanks"]>=2 and q["hilus"]==1]
    assert len(roster)==42 and [q["animal"] for q in extra]==['YutaMouse38']
    with ThreadPoolExecutor(6) as pool:
        rows=list(pool.map(fetch,[dict(extra[0],group="challenge")]+roster))
    cohorts=[]
    for g in ["train","test","challenge"]:
        sub=[a for a in rows if a["group"]==g and a["reason"]=="pass"]
        mice={a["animal"] for a in sub}
        print(g,len(mice),len(sub),sum(a["blocks"] for a in sub))
        assert not any(mice&v for v in cohorts)
        assert g=="challenge" or len(mice)>=5
        cohorts.append(mice)
    Path("fresh.json").write_text(json.dumps(rows,indent=1)+"\n")
