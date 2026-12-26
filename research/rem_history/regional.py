"""Post hoc audit of matched regional contrasts and animal influence. No refitting."""
import numpy as np
import pandas as pd
from scorelag import read, KEY, MODELS


def paired():
    d = read("per_date").set_index(["p","model",*KEY,"area"])[["2","5","W"]]
    gap = d.xs("CA3",level="area")-d.xs("DG",level="area")
    assert len(gap)==380 and gap.notna().all().all()
    rows = []
    for p in (5,10,12,15):
        obs = gap.loc[p,"test"]
        means = obs.groupby("animal").mean()
        loo = ((means.sum()-means)/6).reindex(obs.index,level="animal")
        for k in MODELS+["mean"]:
            pred = gap.loc[p,k] if k!="mean" else loo
            assert pred.index.equals(obs.index)
            u = pred.groupby("animal").mean()
            err = abs(pred-obs).groupby("animal").mean()
            rows.append(dict(order=p,model=k,observed=means.W.mean(),predicted=u.W.mean(),
                             sign_match=int((u.W*means.W>0).sum()),window=err.W.mean(),
                             distance=err[["2","5"]].values.mean()))
    z = pd.DataFrame(rows)
    z.to_csv("region_gap.csv",index=False)
    print(z[z.model.isin(["slow","both","mean"])].round(5).to_string(index=False))


def influence():
    d = read("animal_errors")
    rows = []
    for area,g in d.groupby("area"):
        for metric in ("distance","window"):
            w = g.pivot(index=["animal","order"],columns="model",values=metric)
            assert w.shape==(28,5)
            for k in ("slow","both"):
                for ref in ("short","mean"):
                    gain = (w[ref]-w[k]).groupby("animal").mean()
                    omit = (gain.sum()-gain)/6
                    rows.append(dict(area=area,metric=metric,model=k,reference=ref,
                                     gain=gain.mean(),wins=int((gain>0).sum()),
                                     omit_min=omit.min(),omit_max=omit.max()))
    q = pd.DataFrame(rows)
    q.to_csv("influence.csv",index=False)
    print(q.query("reference=='mean'").round(5).to_string(index=False))


if __name__=="__main__":
    paired()
    influence()
