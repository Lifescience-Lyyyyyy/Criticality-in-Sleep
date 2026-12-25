"""Post hoc checks. Vary the silence definition, then separate the two parts of relative delta."""
from collections import defaultdict
import json
import numpy as np
import pandas as pd
from steps import off,jitter,moving,aligned,CUTS,BASIS,depth


def silence(y):
    # Never join adjacent blocks. Count a censored boundary run by its observed length.
    s = y.shape
    edges = np.diff(np.pad((y==0).astype(np.int8),((0,0),(1,1))),axis=1)
    row,b = np.where(edges==1)
    e = np.where(edges==-1)[1]
    masks=[]
    for keep in [(e-b>=2)&(e-b<=10),e-b>10]:
        x = np.zeros((s[0],s[1]+1),dtype=np.int8)
        x[row[keep],b[keep]]=1
        x[row[keep],e[keep]]=-1
        masks.append(x[:,:-1].cumsum(axis=1,dtype=np.int8))
    return np.stack([off(y),*masks])


def session(r,old):
    rng = np.random.default_rng(2501+int(r["asset"][:8],16))
    with np.load(r["asset"]+".npz") as z:
        x = z["counts"]
        lfp = depth(z["lfp"])
    h = min(12,x.shape[2]//3)
    overlap = np.array([any(abs(t-u)<20-1e-7 for u in old.get(r["asset"],[])) for t in r["starts"]])
    clean = np.repeat(~overlap.reshape(-1,6).any(1),6)
    lfp["logtotal"] = lfp["logdelta"]-np.log(lfp["delta"]/100)
    lfp["loghigher"] = lfp["logtotal"]+np.log1p(-lfp["delta"]/100)
    data = defaultdict(list)
    for _ in range(12):
        groups = rng.permutation(x.shape[-1])[:3*h].reshape(3,h)
        for j in range(3):
            ai,bi,ci = np.roll(groups,j,axis=0)
            v = x[:,:,ai].sum(axis=2).reshape(len(x),10,50).mean(-1)
            c = x[:,:,ci]
            coef = v@BASIS.T
            k = np.abs(coef).argmax(axis=1)
            sign = np.sign(coef[np.arange(len(x)),k])
            assert np.ptp(v,axis=1).min()>0
            real = silence(c.sum(2))
            rnd = np.mean([silence(jitter(c,rng)) for _ in range(16)],axis=0)
            def add(name,d):
                a,b = aligned(d,k,sign)
                data[name].append(a-b)
            for i,label in enumerate(["strict","relaxed","long"]):
                add(label+"_raw",100*moving(real[i]))
                add(label,100*moving(real[i]-rnd[i]))
            for key,p in lfp.items():
                add(key,p[:,CUTS]-p[:,CUTS-2])
    values = pd.DataFrame({k:np.mean(u,axis=0) for k,u in data.items()})
    values["total_silent"] = values.relaxed+values.long
    return [dict(asset=r["asset"],animal=r["animal"],scope=key,n=len(v),**v.mean().to_dict())
            for key,v in [("all",values),("nonoverlap",values[clean])] if len(v)]


if __name__=="__main__":
    old = {r["asset_id"]:[b["t"] for b in r["blocks"] if b["state"]=="NREM"]
           for r in json.load(open("annotations.json"))}
    rows=[]
    for r in json.load(open("selected.json")):
        if r["area"]=="DG":
            rows+=session(r,old)
            print(r["animal"],r["day"],flush=True)
    result = pd.DataFrame(rows)
    q = result[result.scope=="all"].set_index("asset")
    primary = pd.read_csv("dg_sessions.csv")
    v = primary[primary.direction=="both"].set_index("asset").loc[q.index]
    assert np.allclose(v.excess,q.strict) and np.allclose(v.delta,q.delta)
    result.to_csv("sensitivity.csv",index=False,float_format="%.12g")
    by = result.groupby(["scope","animal"]).mean(numeric_only=True)
    print(result.groupby("scope").n.sum())
    print(by.groupby("scope").mean().T.round(5))
    print((by>0).groupby("scope").sum().T)
