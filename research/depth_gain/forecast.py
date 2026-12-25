"""Freeze field-conditioned forecasts before the pinned distance estimator is run."""
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
from functools import lru_cache
import json
import numpy as np
import pandas as pd
from scipy.linalg import toeplitz
from dynamics import T, projection, covariance
from measure import start, file, field, design, ARMS, read


@lru_cache(None)
def kernel(w):
    # The four 5-s rates are constant within each 125-bin interval.
    basis=np.repeat(np.eye(4),125,axis=0).reshape(-1,w,4)
    h=(basis-basis.mean(1,keepdims=True)).reshape(T,4)
    return np.array([h.T@np.roll(h,k,axis=0)/T for k in range(11)])


def moments(y,w):
    return np.einsum("kij,ij->k",kernel(w),y.T@y/len(y))


def check():
    y=np.random.default_rng(611).normal(size=(12,4))
    for w in [50,125,500]:
        x=np.repeat(y,125,axis=1).reshape(len(y),-1,w)
        x=(x-x.mean(2,keepdims=True)).reshape(len(y),T)
        c=[(x*np.roll(x,k,axis=1)).mean() for k in range(11)]
        assert np.allclose(moments(y,w),c)
    assert not kernel(125).any()
    receipt=read("space_receipt")
    assert receipt["input_sha256"]==sha256(Path("space.json").read_bytes()).hexdigest()
    assert receipt["fits"]==receipt["valid"]==6426


def make():
    check()
    old={x["id"]:x for x in read("space")}
    plan=pd.read_csv("schedule.csv")
    plan=plan[plan.kind.isin(["clean","gain"])].pivot(
        index=["asset","animal","day","state","area","m","blocks","seconds"],columns="kind",values="id").reset_index()
    weights=pd.read_csv("weights.csv").query("model=='gain'").set_index(["test","state","area"])
    params=pd.read_csv("coeff.csv").set_index(["test","phase","area","arm"])
    _,rows,scale=start()
    fields={}
    for r in rows:
        with np.load(file(r)) as z:
            fields[r["asset"],r["state"]]=field(r,z,scale)
    profiles,trial,adjust=[],[],[]
    errors=[]
    train_cache={}
    def prediction(mouse,state,area,arm,f):
        b=params.loc[mouse,state,area,arm]
        assert mouse not in b.training.split("|")
        return design(f,arm)@np.array([b.norm] if arm=="fixed" else [b.norm,b.mod_norm])

    for row in plan.to_dict("records"):
        asset,mouse,state,a=row["asset"],row["animal"],row["state"],row["area"]
        part="rest" if row["day"]=="other" else state
        if (asset,part) not in fields:
            continue
        n,m,w=row["blocks"],row["m"],row["seconds"]*25
        f=fields[asset,part]
        assert n==len(f["x"])
        p=weights.loc[mouse,state,a]
        assert mouse not in p.training.split("|")
        c=(projection(w)@covariance(p,m))[:11]
        gamma=lambda y:y[1:]/y[0]*(1-1/(n*T))
        errors.append(max(abs(gamma(c)-old[row["gain"]]["gamma"])))
        for arm in ARMS:
            if w==125:
                row[arm]=row["gain"]
                continue
            key=mouse,state,a,arm,w
            if key not in train_cache:
                reference=defaultdict(list)
                for t in rows:
                    if t["animal"]==mouse or t["phase"]!=state:
                        continue
                    if t["sample"]!=("reserve" if state=="NREM" else "paired"):
                        continue
                    ft=fields[t["asset"],t["state"]]
                    pred=prediction(mouse,state,a,arm,ft)
                    reference[t["animal"]].append(moments(pred,w))
                assert len(reference)==6
                train_cache[key]=np.mean([np.mean(v,axis=0) for v in reference.values()],axis=0)
            target=moments(prediction(mouse,state,a,arm,f),w)
            offset=train_cache[key]
            b=c+target-offset
            g=gamma(b)
            assert b[0]>0 and np.linalg.eigvalsh(toeplitz(np.r_[1.,g])).min()>0
            code="d"+str(len(profiles))
            row[arm]=code
            profiles.append(dict(id=code,bins=n*T,width_ms=40,gamma=g.tolist(),order=5,
                                 alternate_order=10,residual_5=None,residual_10=None))
            adjust.append(dict(id=code,base=c[0],forecast=target[0],training=offset[0]))
        trial.append(row)
    assert len(errors)==348 and max(errors)<1e-9
    for q in read("triad")[:8]:
        profiles.append(dict(q,id="audit_"+q["id"]))
    assert len(profiles)==704 and len({p["id"] for p in profiles})==len(profiles)
    print("Baseline replays",len(errors),max(errors),"New incl. anchors",len(profiles))
    Path("depth.json").write_text(json.dumps(profiles,separators=(",",":"),allow_nan=False)+"\n")
    pd.DataFrame(trial).to_csv("design.csv",index=False)
    pd.DataFrame(adjust).to_csv("adjustments.csv",index=False)


if __name__=="__main__":
    make()
