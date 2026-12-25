"""Secondary controls. Coarse vs ordered history and a simultaneously recorded region."""
from concurrent.futures import ProcessPoolExecutor
import json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import h5py,remfile
from extract import source
from transfer import train,design,prediction,score


def control(r):
    uid = r["asset"]
    file = Path(uid+".ca1.npz")
    if file.exists():
        return
    url,meta = source(r["ds"],{"asset_id":uid})
    assert meta["digest"]["dandi:sha2-256"]==r["sha256"]
    with remfile.File(url) as z,h5py.File(z,"r") as f:
        u=f["units"]
        field = "cell_area" if r["ds"]=="001695" else "location"
        ids=np.flatnonzero(u[field].asstr()[:]=="CA1")
        names=u["id"][:][ids].astype(str)
        assert not set(names).intersection(r["units"])
        if len(ids)<10:
            return
        edges=np.r_[0,u["spike_times_index"][:]].astype(int)
        raw=u["spike_times"][:]
        assert edges[-1]==len(raw)
    bins=np.array(r["starts"])[:,None]+np.arange(4001)*.005-1e-10
    y=np.stack([np.diff(np.searchsorted(raw[edges[i]:edges[i+1]],bins),axis=1) for i in ids],axis=2)
    assert y.min()>=0 and y.max()<256 and y.sum()>0
    np.savez_compressed(file,counts=y.astype(np.uint8),ids=names)


def compare(tr,r):
    uid = r["asset"]
    seed = int(uid[:8],16)
    file = Path(uid+".ca1.npz")
    with np.load(uid+".npz") as z:
        x=z["counts"]
    h=min(10,x.shape[-1]//2)
    c=design(x,h,np.random.default_rng(seed))
    ref=prediction(tr,c)
    reverse=np.eye(9)
    reverse[3:7]=reverse[3:7][::-1].copy()
    flat=np.eye(9)
    flat[3:7,3:7]=.25
    old=prediction(tr,reverse@c@reverse.T)["older"]
    avg=prediction(tr,flat@c@flat.T)["older"]
    mean_gain=score(flat@tr@flat.T,flat@c@flat.T,[1,2,3])-ref["recent"]
    row=dict(asset=uid,cohort=r["day"],animal=r["animal"],ordered=ref["older"],
             reverse=old,flat=avg,trained_mean=mean_gain)
    if file.exists():
        with np.load(file) as z:
            y=z["counts"]
            row["ca1_ids"]=" ".join(z["ids"])
        h=min(h,y.shape[2]//2)
        a=prediction(tr,design(x,h,np.random.default_rng(seed)))
        b=prediction(tr,design(y,h,np.random.default_rng(seed)))
        row.update(h=h,ca1_hash=hashlib.sha256(y.tobytes()).hexdigest(),ca3=a["older"],ca1=b["older"],
                   difference=a["older"]-b["older"])
    return row

if __name__=="__main__":
    ref = np.mean(list(train().values()),axis=0)
    rows = [r for r in json.load(open("selected.json")) if r["eligible"] and r["day"].startswith("mouse")]
    with ProcessPoolExecutor(5) as pool:
        for i,_ in enumerate(pool.map(control,rows),1):
            if i%10==0:print("Paired extraction",i,flush=True)
    d = pd.DataFrame([compare(ref,r) for r in rows])
    prev=pd.read_csv("ca_sessions.csv")
    assert np.allclose(d.ordered,prev[prev["mode"]=="main"].set_index("asset").loc[d.asset,"older"])
    t=d.groupby(["cohort","animal"]).mean(numeric_only=True)*100
    print("Paired sessions",d.ca1.count(),len(d))
    print(t.round(3).to_string())
    print(t.groupby(level=0).mean().round(3))
    print(t.mean().round(4), (t>0).sum())
    d.to_csv("control_sessions.csv",index=False,float_format="%.12g")
    (t/100).reset_index().to_csv("control_animals.csv",index=False,float_format="%.12g")
