"""Score predeclared reference models on Colab after extraction and calibration checks."""
import json
from itertools import product
import numpy as np
import pandas as pd
from response import center, windows, private, banks, weights, gain, correlations

AREAS = ("DG","CA3")
METRICS = "hz scaled r2 wrong_r2 r null net gap gap_null gap_net".split()
KEYS = ["day","subset","reference","area"]


def populations(row,raw):
    key = row["asset"]
    ext = row["day"]=="unstaged"
    rng = np.random.default_rng(int(key[:8],16))
    for subset in (["all"] if ext else ["all","off_shank","separate"]):
        x = raw.copy()
        pools = {}
        if subset=="off_shank":
            x = {a:x[a][:,:,np.array(row[a])!=row["shank"]] for a in AREAS}
        if subset=="separate":
            pools = {a:banks(np.array(row[a])) for a in AREAS}
            k = min(len(g) for pair in pools.values() for g in pair)
        else:
            k = min(x[a].shape[2]//2 for a in AREAS)
        if k<2:
            continue
        series = {a:windows(x[a]) for a in AREAS}
        for a,b in (AREAS,AREAS[::-1]):
            w = weights(x[a].shape[2],k,rng,pools.get(a))
            yield subset,x,series,a,b,k,w


def measure(row):
    key = row["asset"]
    ext = row["day"]=="unstaged"
    with np.load(key+".npz") as z:
        raw = {a:z[a] for a in AREAS}
        if ext:
            ref = {"cortex":windows(z["cortex"])[0].mean(2)}
            other = windows(z["CA1"])[0].mean(2)
        else:
            ref = {"relative":-center(z["relative"]),"absolute":center(z["absolute"])}
    for subset,x,series,a,b,k,w in populations(row,raw):
        ys = series[a]
        v = private(x[a])
        primary = next(iter(ref))
        controls = {name:t[:,:,None] for name,t in ref.items()}
        if ext:
            controls["cortex_CA1"] = np.stack([ref[primary],other],axis=2)
        base = controls["cortex_CA1"] if ext else controls[primary]
        controls["joint"] = np.dstack([base,series[b][0].mean(2)])
        controls["opposite"] = series[b][0].mean(2,keepdims=True)
        for name,design in dict(raw=None,**controls).items():
            result = correlations(ys,design,w)
            if design is not None:
                result.update(gain(ys[0],design,v))
            yield dict(asset=key,animal=row["animal"],day=row["day"],area=a,subset=subset,
                       units=x[a].shape[2],per_group=k,reference=name,**result)


def describe(x):
    out = dict(n=len(x),**x[METRICS].mean().to_dict())
    for metric in ("scaled","r2","net","gap_net"):
        z = x[metric].values
        out[metric+"_pos"] = np.sum(z>0)
        if metric in ("net","gap_net") and len(x)>1:
            loo = (z.sum()-z)/(len(z)-1)
            out[metric+"_min"],out[metric+"_max"] = loo.min(),loo.max()
            perm = np.array(list(product([-1,1],repeat=len(z))))@z
            out[metric+"_p"] = np.mean(abs(perm)>=abs(z.sum())-1e-12)
    return out


if __name__=="__main__":
    rows = json.load(open("reference.json"))
    df = pd.DataFrame([x for r in rows if r["status"]=="ok" for x in measure(r)])
    assert np.isfinite(df[METRICS[4:]]).all().all()
    assert np.isfinite(df[df.reference!="raw"][METRICS]).all().all()
    df.to_csv("sessions.csv",index=False)
    d = pd.concat([df,df[df.day!="unstaged"].assign(day="combined")])
    mice = d.groupby(KEYS+["animal"])[METRICS].mean().reset_index()
    mice.to_csv("animals.csv",index=False)
    table = pd.DataFrame([dict(**dict(zip(KEYS,k)),**describe(u)) for k,u in mice.groupby(KEYS)])
    table.to_csv("summary.csv",index=False)
    show = table[(table.subset=="all")&table.reference.isin(["relative","cortex","joint"])]
    print(show[["day","area","reference","n","hz","scaled","r2","net","gap_net"]].round(5).to_string(index=False))
