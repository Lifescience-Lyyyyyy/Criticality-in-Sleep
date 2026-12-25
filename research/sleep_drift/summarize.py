"""Animal-level scores. Retain only complete comparisons at the relevant order."""
from itertools import product
import json
import numpy as np
import pandas as pd
from score import CELLS, contrasts

SCALES = ["state","bout","120","60","20","10","5","2"]


def estimates():
    frames = []
    for name in ("dg","dc","drift"):
        t = pd.DataFrame(json.load(open(name+".json"))).set_index("id")
        fits = pd.read_csv(name+"_fits.csv").pivot(index="id",columns="order",values="d2")
        assert set(t.index)==set(fits.index)
        if name!="drift":
            t = t[t["mask"]=="111"].copy()
            t["mode"] = {"dg":"state","dc":"20"}[name]
        t["cell"] = t.area+"_"+t.state
        frames.append(t.join(fits))
    return pd.concat(frames,ignore_index=True)


def paired(df):
    out = []
    for (day,animal),d in df.groupby(["day","animal"]):
        for p in (5,10):
            modes = d.pivot(index="mode",columns="cell",values=p)[CELLS]
            for key in SCALES+["ar5","ar8","base5","base8"]:
                v = modes.loc[key].to_numpy()
                if key.startswith("base"):
                    v = np.repeat(v[0],4)
                if np.isfinite(v).all():
                    out.append(dict(day=day,animal=animal,order=p,mode=key,**contrasts(v)))
    return pd.DataFrame(out)


def differences(scores):
    out = []
    for (day,p),d in scores.groupby(["day","order"]):
        y = d.pivot(index="animal",columns="mode",values="D")
        for a,b in [("state","bout"),("bout","20"),("state","20"),("20","10"),("20","5"),("20","2")]:
            v = (y[a]-y[b]).dropna().to_numpy()
            z = dict(day=day,order=p,comparison=a+"-"+b,n=len(v),mean=v.mean(),positive=sum(v>0))
            if day=="first" and p==5 and a+"-"+b in ("state-bout","bout-20"):
                null = np.array(list(product([-1,1],repeat=len(v))))@v
                z["p"] = np.mean(abs(null)>=abs(v.sum())-1.e-12)
            out.append(z)
    t = sorted([v for v in out if "p" in v],key=lambda v:v["p"])
    t[0]["holm"] = min(1.,2*t[0]["p"])
    t[1]["holm"] = max(t[0]["holm"],t[1]["p"])
    return pd.DataFrame(out)


def varparts():
    v = pd.read_csv("variance.csv",dtype={"scale":str}).pivot(
        index=["animal","day","area","state"],columns="scale",values="removed")
    out = pd.DataFrame(index=v.index)
    for a,b in zip(SCALES[:4],SCALES[1:5]):
        out[a+"_"+b] = v[b]-v[a]
    assert out.min().min()>-1.e-9 and np.allclose(out.sum(axis=1),v["20"])
    out["total"] = v["20"]
    out["between_fraction"] = v.bout/v["20"]
    return out.reset_index()


if __name__=="__main__":
    animals = paired(estimates())
    differences_df = differences(animals)
    summary = animals.groupby(["day","order","mode"])[["D","DG","CA3","NREM","REM"]].mean()
    summary["n"] = animals.groupby(["day","order","mode"]).size()
    summary = summary.reset_index()
    powers = varparts()
    print(summary.pivot(index="mode",columns=["day","order"],values="D").round(5).to_string())
    print(differences_df.dropna(subset=["p"]).to_string(index=False))
    print(powers.groupby(["day","area","state"]).mean(numeric_only=True).round(5).to_string())
    for name,t in [("animals",animals),("comparisons",differences_df),("summary",summary),("parts",powers)]:
        t.to_csv(name+".csv",index=False,float_format="%.12g")
