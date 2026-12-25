"""Compute half-population effects and held-out reconstruction diagnostics."""
import pandas as pd
import numpy as np

KEY = ["day","animal","order"]


def fits():
    f = pd.read_csv("held_fits.csv")
    f[["day","animal","state","area","mode"]] = f.id.str.split("_",expand=True)
    assert set(f.state)=={"NREM"}
    d = f.pivot(index=KEY,columns=["mode","area"],values="d2").dropna()
    v = d.xs("DG",axis=1,level=1)-d.xs("CA3",axis=1,level=1)
    s = pd.DataFrame(index=v.index)
    for kind in ("data","phase"):
        s[kind] = v[kind+"2"]-v.base
        for model in ("wave","step"):
            name = kind+"_"+model
            s[name] = v[kind+"2"]-v[kind+model]
            s[name+"_drop"] = s[kind]-s[name]
    for model in ("wave","step"):
        s[model+"_extra"] = s["data_"+model+"_drop"]-s["phase_"+model+"_drop"]
    return s


def rates():
    t = pd.read_csv("readout.csv")
    d = t.pivot(index=["day","animal","state","area","model"],columns="source",values="r2")
    d["mismatch"] = t[t.source=="data"].set_index(d.index.names)["shift"]
    d["extra"] = d.data-d.phase
    return d


def transfer():
    a = pd.read_csv("changes.csv").query("state=='NREM'")
    rows = []
    for order,g in a.groupby("order"):
        first = g[g.day=="first"].set_index("animal")
        other = g[g.day=="repeat"].set_index("animal")
        for animal in first.index:
            target = other.loc[animal,"observed"]
            train = first.drop(index=animal)
            for mode in ["observed","short","own","fast","full"]:
                estimate = first.loc[animal,mode]
                rows.append(dict(animal=animal,order=order,mode=mode,target=target,first=estimate,
                    paired_error=abs(estimate-target),group_error=abs(train[mode].mean()-target)))
    return pd.DataFrame(rows)


if __name__=="__main__":
    s = fits()
    out = s.groupby(["day","order"]).mean()
    print(out.T.round(5))
    print((s[["data_wave_drop","data_step_drop","step_extra"]]>0).groupby(["day","order"]).sum())
    r = rates()
    rmean = r.groupby(["day","state","area","model"]).mean()
    print(rmean.round(5).to_string())
    print((r[["data","extra"]]>0).groupby(["day","state","area","model"]).sum())
    future = transfer()
    print(future.groupby(["order","mode"])[["paired_error","group_error"]].mean().round(4))
    for name,x in [("held_animals",s),("held_summary",out),("rates",r),("rate_summary",rmean)]:
        x.reset_index().to_csv(name+".csv",index=False,float_format="%.12g")
    future.to_csv("transfer.csv",index=False,float_format="%.12g")
