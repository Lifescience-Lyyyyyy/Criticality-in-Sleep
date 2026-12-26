"""Exploratory duration-matched control and sampling scale for the occupancy proxy."""
import numpy as np
import pandas as pd
from evaluate import KEY
from detect import CORE


def contrast(x,y,j,a,n):
    u,v = x[j,a:a+n].mean(1),y[j,a:a+n].mean(1)
    hz = np.array([u.mean(),v.mean()])/.04
    u,v = u-u.mean(),v-v.mean()
    return np.r_[hz,u@v,u@u,v@v,u[1:]@u[:-1],v[1:]@v[:-1]]


def summarize(rows):
    n = np.array([r[0] for r in rows])
    z = np.stack([r[1] for r in rows])
    hz = np.average(z[:,:2],axis=0,weights=n)
    uv,uu,vv,lagx,lagy = z[:,2:].sum(0)
    return np.r_[hz,uv/np.sqrt(uu*vv),lagx/uu,lagy/vv]


def run():
    info = pd.read_csv("occupancy.csv")
    matched, noise = [], []
    for r in info.itertuples():
        meta = dict(animal=r.animal,date=r.date,asset=r.asset,rule=r.rule)
        with np.load(r.asset+"_class.npz") as z:
            p,t = z[r.rule+"P"],z[r.rule+"T"]
        with np.load(r.asset+".npz") as z:
            x,y = z["DG"],z["CA3"]
        f = p[:,CORE].mean(1)
        assert np.isclose(f.mean(),r.fraction)
        noise.append(dict(meta,fraction=f.mean(),var_mean=f.var(ddof=1)/len(f)))
        events,controls = [],[]
        for j in np.flatnonzero(p.any(1)):
            # One longest event per block, nearest equally long tonic interval.
            edges = np.flatnonzero(np.diff(np.r_[False,p[j],False])).reshape(-1,2)
            a,b = max(edges,key=lambda h:h[1]-h[0])
            n = b-a
            ok = np.flatnonzero(np.convolve(t[j].astype(int),np.ones(n,int),"valid")==n)
            if not len(ok):
                continue
            c = ok[np.argmin(abs(ok-a))]
            events.append((n,contrast(x,y,j,a,n)))
            controls.append((n,contrast(x,y,j,c,n)))
        if events:
            for label,a,b in zip(["DG_Hz","CA3_Hz","synchrony","DG_lag","CA3_lag"],
                                 summarize(events),summarize(controls)):
                matched.append(dict(meta,pairs=len(events),metric=label,event=a,control=b,diff=a-b))
    m = pd.DataFrame(matched)
    m.to_csv("matched.csv",index=False)
    m = m[m.rule=="first"]
    print("pairs",m[m.metric=="DG_Hz"].pairs.sum(),m.asset.nunique())
    w = m.groupby(["metric"]+KEY)[["event","control","diff"]].mean().groupby(["metric","animal"]).mean()
    print(w.groupby("metric").mean(),(w["diff"]>0).groupby("metric").sum())
    df = pd.DataFrame(noise)
    df.to_csv("sampling.csv",index=False)
    for rule,sub in df.groupby("rule"):
        by = sub.groupby(KEY)
        date_noise = by.var_mean.sum()/by.size()**2
        print(rule,"block independence, observed",date_noise.groupby("animal").mean().mean(),
              by.fraction.mean().groupby("animal").var().mean())


if __name__=="__main__":
    run()
