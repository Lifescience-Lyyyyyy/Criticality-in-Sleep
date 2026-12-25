"""Exploratory timing and sample-size checks after the rate analysis. No distance refits."""
from collections import defaultdict
import numpy as np
import pandas as pd
from measure import start,signals,AREAS


def slope(x,d,y):
    a=(x*x).sum(-1)
    b=(x*y).sum(-1)
    return (a.sum(-1)*(b*d).sum(-1)-(a*d).sum(-1)*b.sum(-1))/(a.sum(-1)*(a*d*d).sum(-1)-(a*d).sum(-1)**2)


if __name__=="__main__":
    from pathlib import Path
    from hashlib import sha256
    files=[Path("slopes.csv"),Path("coverage.csv")]
    locked=[sha256(p.read_bytes()).digest() for p in files]
    data=signals(*start())
    assert locked==[sha256(p.read_bytes()).digest() for p in files]
    group=defaultdict(list)
    tests=[]
    sims=defaultdict(list)
    for f in data:
        if f["phase"]!="NREM":
            continue
        ok=f["ok"]
        d=f["d"][ok]
        x=f["x"][ok]
        y=f["y"][ok]
        rel=f["rel"][ok]
        a,b=rel[:,:2].mean(1),rel[:,2:].mean(1)
        short=(a-a.mean())/a.std()
        dx=x[:,3:]-x[:,2:3]
        dy=y[:,3:]-y[:,2:3]
        t={k:f[k] for k in ("asset","area","sample","animal")}
        mod=slope(x,d,y)
        assert np.isclose(mod,np.linalg.lstsq(np.stack((x,x*d[:,None]),-1).reshape(-1,2),y.ravel(),rcond=None)[0][1])
        tests.append(dict(t,r20=np.corrcoef(d,rel.mean(1))[0,1],far_r=np.corrcoef(d,b)[0,1],
                          close_r=np.corrcoef(a,b)[0,1],far=slope(dx,d,dy),close=slope(dx,short,dy),b=mod))
        group[t["asset"],t["area"]].append((t["sample"],x,d,y,mod))
    for (asset,a),items in group.items():
        if len(items)!=2:
            continue
        old,small=sorted(items,key=lambda u:-len(u[1]))
        assert old[0]=="reserve" and small[0]=="paired"
        _,x,d,y,ref=old
        sample=next(f for f in data if f["asset"]==asset and f["sample"]=="reserve" and f["area"]==a)
        # Identical draws for DG and CA3.
        rng=np.random.default_rng([751,int(asset[:8],16)])
        take=rng.random((2000,len(d))).argsort(axis=1)[:,:len(small[1])]
        sims[sample["animal"],a].append(slope(x[take],d[take],y[take]))
    df=pd.DataFrame(tests)
    df.to_csv("timing.csv",index=False)
    mice=df.groupby(["sample","animal","area"]).mean(numeric_only=True)
    mice.to_csv("timing_animals.csv")
    print(mice.groupby(["sample","area"]).mean().round(5).to_string())
    out=[]
    for a in AREAS:
        v=np.array([np.mean(c,axis=0) for (_,area),c in sims.items() if area==a])
        assert v.shape==(7,2000)
        means=v.mean(0)
        observed=mice.xs(("paired",a),level=("sample","area")).b.mean()
        out.append(dict(area=a,observed=observed,lower=np.quantile(means,.025),upper=np.quantile(means,.975),
                        negative=(means<0).mean(),mean=means.mean(),sd=means.std()))
    print(pd.DataFrame(out).round(6).to_string(index=False))
    pd.DataFrame(out).to_csv("subsampling.csv",index=False)
