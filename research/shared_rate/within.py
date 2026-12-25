"""Additional controls for incomplete observation of shared firing activity."""
import json
import numpy as np
import pandas as pd
from history import score
from lag import population, recent_and_old, evaluation


def extended(r):
    with np.load(r["asset"]+".npz") as z:
        def rate(k):
            x=z[k]
            return x.reshape(len(x),500,-1,x.shape[2]).sum(2)
        y,p=rate("CA3"),rate("CA1")
        h=min(10,y.shape[-1]//2,p.shape[-1]//2)
        a=recent_and_old(population(y,h,int(r["asset"][:8],16)),"main")
        other=a.reshape(12,2,*a.shape[1:])[:,::-1].reshape(a.shape)
        def extra(x):
            b=recent_and_old(x.mean(2)[None],"main")[:,:,:,1:]
            return np.broadcast_to(b,a.shape[:-1]+(3,))
        features=[a,extra(p),other[:,:,:,1:]]
        if "RSC" in z:features.append(extra(rate("RSC")))
    x=np.concatenate(features,axis=-1)
    d=x.reshape(-1,x.shape[-1])
    c=d.T@d
    return c/c[0,0]


def evaluate(rows,mode):
    n=13 if mode=="RSC" else 10
    rows=[(r,c[:n,:n]) for r,c in rows if len(c)>=n]
    means={a:np.mean([c for r,c in rows if r["animal"]==a],axis=0) for a in sorted({r["animal"] for r,c in rows})}
    ds={r["animal"]:r["ds"] for r,c in rows}
    for r,c in rows:
        tr=np.mean([v for a,v in means.items() if a!=r["animal"] and (mode!="study" or ds[a]!=r["ds"])],axis=0)
        def pair(add):
            cols=[1,2,4,5,6]+add
            return 100*score(tr,c,cols),100*score(tr,c,cols+[3])
        def delta(a):return a[1]-a[0]
        ref=pair([])
        sec=pair([7,8,9])
        out=dict(asset=r["asset"],cohort=r["ds"],mode=mode,animal=r["animal"],after_ca1=delta(ref),
                 after_peer=delta(sec),peer_added=sec[1]-ref[1],peer_first=sec[0]-ref[0])
        if mode=="RSC":
            cortex=pair([10,11,12])
            both=pair(list(range(7,13)))
            out.update(after_cortex=delta(cortex),after_both=delta(both),cortex_added=cortex[1]-ref[1],
                       cortex_first=cortex[0]-ref[0])
        yield out


if __name__=="__main__":
    rows=[(r,extended(r)) for r in json.load(open("pairs.json")) if r["area"]=="CA3"]
    s=pd.DataFrame([q for mode in ("main","study","RSC") for q in evaluate(rows,mode)])
    lag=pd.read_csv("lag_sessions.csv")
    for mode in ["main","study"]:
        t=s[s["mode"]==mode]
        ref=lag[(lag.ref=="CA1")&(lag["mode"]==mode)].set_index("asset")
        assert np.allclose(t.after_ca1,ref.loc[t.asset,"left"])
    v=s.groupby(["mode","cohort","animal"]).mean(numeric_only=True).reset_index()
    print(v.groupby("mode").mean(numeric_only=True).round(5).T.to_string())
    print(v.groupby(["mode","cohort"]).mean(numeric_only=True).round(4).T.to_string())
    print(v[v["mode"]=="RSC"].round(4).to_string(index=False))
    print(v[v["mode"]=="main"][["animal","after_ca1","after_peer","peer_added"]].round(3).to_string(index=False))
    s.to_csv("extra_sessions.csv",index=False,float_format="%.12g")
    v.to_csv("extra_animals.csv",index=False,float_format="%.12g")
