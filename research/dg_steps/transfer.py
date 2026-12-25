"""Transfer mouse CA3 prediction weights to unseen dates and independent subjects, no refit."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from history import design,score
from fetch import STATES,AREAS

MODELS = {"recent":[1,2],"history":[1,2,3,4,5,6],"shared":[1,2,7],"both":[1,2,3,4,5,6,7]}


def train():
    # Iterate in the original order to replay the exact split stream.
    rng = np.random.default_rng(12610)
    orig = pd.read_csv("history.csv").set_index(["animal","day","state","area"])
    sessions = json.load(open("sessions.json"))
    stats = {}
    for area in AREAS:
        for r in sessions:
            key = r["animal"],r["day"],"NREM",area
            with np.load(r["day"]+"_"+r["animal"]+".npz") as z:
                stats[key] = design(z[area+"_NREM"],r["m"]//2,rng)
    err = 0
    for (animal,day,state,area),c in stats.items():
        ref = [v for (a,d,_,region),v in stats.items() if region==area and d=="first" and a!=animal]
        assert len(ref)==6
        for k,cols in MODELS.items():
            err = max(err,abs(score(np.mean(ref,axis=0),c,cols)-orig.loc[(animal,day,state,area),k]))
    assert err<1.e-9
    print("Maximum reference error",err)
    return {a:v for (a,d,_,r),v in stats.items() if d=="first" and r=="CA3"}


def prediction(train,test):
    q = {k:score(train,test,cols) for k,cols in MODELS.items()}
    return dict(**q,older=q["history"]-q["recent"],conditional=q["both"]-q["shared"])


def variants(z,h,seed):
    # Recreate the exact draw sequence of history.design. Keep the detector and target disjoint.
    rng = np.random.default_rng(seed)
    n = len(z)
    x = z.reshape(n,500,8,-1).sum(2).astype(float)
    ix = np.stack([rng.permutation(x.shape[-1])[:2*h] for _ in range(12)]).reshape(-1,h)
    a = np.stack([x[:,:,i].mean(2) for i in ix])
    m = a.mean(2,keepdims=True)
    center = (m.sum(1,keepdims=True)-m)/(n-1)
    for mode in ["main","early","shuffled"]:
        v = a-center if mode!="early" else a[:,n//2:]-a[:,:n//2].mean((1,2),keepdims=True)
        b = v.reshape(len(v),v.shape[1],10,50).mean(3)
        y = b[:,:,5:]
        other = y.reshape(12,2,v.shape[1],5)[:,::-1].reshape(y.shape)
        recent = v.reshape(len(v),v.shape[1],10,50)[:,:,4:9,-10:].mean(-1)
        previous = b[:,:,4:9]
        older = [b[:,:,5-i:10-i] for i in range(2,6)]
        if mode=="shuffled":
            # Average over all unmatched block assignments, keeping all four older lags together.
            shift = lambda q:(q.sum(axis=1,keepdims=True)-q)/(n-1)
            shifted = np.stack([shift(q) for q in older],axis=-1).reshape(-1,4)
        d = np.stack([y,recent,previous,*older,other],axis=-1).reshape(-1,8)
        c = d.T@d
        if mode=="shuffled":
            fixed = [0,1,2,7]
            cross = d[:,fixed].T@shifted
            c[fixed,3:7] = cross
            c[3:7,fixed] = cross.T
        c = c/c[0,0]
        if mode=="main":
            assert np.allclose(c,design(z,h,np.random.default_rng(seed))[:8,:8])
        yield mode,c


def run():
    ref = train()
    rows = []
    for r in json.load(open("selected.json")):
        if r["area"]!="CA3" or not r["eligible"]:
            continue
        animal = r["animal"]
        assert (animal in ref)==(r["day"]=="date")
        tr = np.mean([c for a,c in ref.items() if a!=animal],axis=0)
        with np.load(r["asset"]+".npz") as z:
            v = z["counts"]
        seed = int(r["asset"][:8],16)
        h = min(10,v.shape[2]//2)
        meta = dict(ds=r["ds"],cohort=r["day"],animal=animal,asset=r["asset"],blocks=len(v))
        for mode,c in variants(v,h,seed):
            rows.append(dict(**meta,h=h,mode=mode,**prediction(tr,c)))
        c = design(v,5,np.random.default_rng(seed))
        rows.append(dict(**meta,h=5,mode="five",**prediction(tr,c)))
    d = pd.DataFrame(rows)
    cols = ["recent","history","older","conditional"]
    by = d.groupby(["cohort","animal","mode"])[cols].mean().reset_index()
    print("Recordings",d[d["mode"]=="main"].groupby(["cohort","animal"]).size().to_dict())
    print((by[by["mode"]=="main"].set_index(["cohort","animal"])[cols]*100).round(3))
    print((by.groupby(["cohort","mode"])[cols].mean()*100).round(3))
    d.to_csv("ca_sessions.csv",index=False,float_format="%.12g")
    by.to_csv("ca_animals.csv",index=False,float_format="%.12g")


if __name__=="__main__":
    run()
