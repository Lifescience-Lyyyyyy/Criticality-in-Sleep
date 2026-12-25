"""Score matched endpoint contrasts by animal. Fits come only from the pinned MATLAB entry."""
from itertools import product
import numpy as np
import pandas as pd

KEY = ["day","animal","order","state"]


def read(file, labels):
    f = pd.read_csv(file+"_fits.csv")
    f[["day","animal","area","state","condition"]] = f.id.str.split("_",expand=True)
    f = f[f.condition.isin(labels)].copy()
    f["condition"] = f.condition.map(labels)
    assert (f.d2.notna()==f.valid).all()
    return f


def tests(scores):
    sample = scores.query("day=='first' and order==5 and state=='NREM'")
    rows = []
    for term in ["long_given_shared","remove_slow"]:
        x = sample[term].to_numpy()
        null = np.array(list(product((-1,1),repeat=len(x))))@x
        loo = (sum(x)-x)/(len(x)-1)
        rows.append(dict(term=term,n=len(x),mean=x.mean(),positive=(x>0).sum(),
                         loo_min=loo.min(),loo_max=loo.max(),p=np.mean(abs(null)>=abs(x.sum())-1e-12)))
    a,b = sorted(rows,key=lambda r:r["p"])
    a["holm"] = min(1.,2*a["p"])
    b["holm"] = max(a["holm"],b["p"])
    return pd.DataFrame(rows)


def effects(x):
    a,b,c,d = x.selfshort,x.own,x.short,x.full
    out = x.copy()
    out["long_given_self"] = b-a
    out["long_given_shared"] = d-c
    out["shared_given_short"] = c-a
    out["shared_given_long"] = d-b
    out["interaction"] = d-b-c+a
    out["long_avg"] = ((b-a)+(d-c))/2
    out["shared_avg"] = ((c-a)+(d-b))/2
    out["alignment"] = x.observed-d
    out["remove_slow"] = d-x.fast
    out["add_slow"] = x.slow-b
    out["slow_avg"] = (out.remove_slow+out.add_slow)/2
    out["fast_avg"] = out.shared_given_long-out.slow_avg
    assert np.allclose(out.observed,a+out.long_avg+out.shared_avg+out.alignment)
    return out


if __name__=="__main__":
    modes = ["selfshort","own","short","full","fast","slow"]
    labels = {k+str(w):k+str(w) for k in modes if k!="short" for w in (20,2)}
    inputs = pd.concat([read("waves",labels),read("dc",{"111":"full20"}),
                        read("drift",{"2":"raw2"}),read("detail",{"null2":"short2","null20":"short20"})])
    t = inputs.pivot(index=KEY+["area"],columns="condition",values="d2")
    assert len(t)==112
    print("Incomplete cell sets:",t[t.isna().any(axis=1)].index.tolist())
    observed = t.raw2-t.full20
    scores = pd.DataFrame({k:t[k+"2"]-t[k+"20"] for k in modes})
    scores["observed"] = observed
    scores = scores.unstack("area").dropna()
    regional = effects(
        scores.xs("DG",axis=1,level=1)-scores.xs("CA3",axis=1,level=1))
    old = pd.read_csv("window_changes.csv").set_index(KEY+["source"]).gap
    for mode,source in [("observed","observed"),("short","stationary")]:
        assert np.allclose(regional[mode],old.xs(source,level="source").loc[regional.index],atol=1e-9)
    g = regional.groupby(["day","order","state"])
    summary = g.mean()
    summary["n"] = g.size()
    print(summary.T.round(4).to_string())
    checks = tests(regional.reset_index())
    print(checks.to_string(index=False))
    print("Absolute difference from observed")
    for k in ["short","own","full","fast","slow"]:
        print(k,(regional[k]-regional.observed).abs().groupby(["day","order","state"]).mean().round(4).values)
    for name,table in [("changes",regional.reset_index()),("summary",summary.reset_index()),("tests",checks)]:
        table.to_csv(name+".csv",index=False,float_format="%.12g")
