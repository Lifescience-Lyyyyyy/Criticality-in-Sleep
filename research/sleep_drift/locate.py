"""Exploratory localization of the 20 to 2 second change, retaining all four cells."""
import numpy as np
import pandas as pd


def by_window(file, labels):
    a = pd.read_csv(file+"_fits.csv")
    a[["day","animal","area","state","condition"]] = a.id.str.split("_",expand=True)
    a = a[a.condition.isin(labels)].copy()
    assert a.valid.all()
    a["seconds"] = a.condition.map(labels)
    return a


if __name__=="__main__":
    real = pd.concat([by_window("dc",{"111":20}),by_window("drift",{"2":2})])
    model = by_window("detail",{"null20":20,"null2":2})
    rows = []
    for name,a in [("observed",real),("stationary",model)]:
        d = a.pivot(index=["day","order","animal","state"],columns=["area","seconds"],values="d2")
        q = d.xs(2,level=1,axis=1)-d.xs(20,level=1,axis=1)
        q["gap"] = q.DG-q.CA3
        q["source"] = name
        rows.append(q.reset_index())
    changes = pd.concat(rows)
    assert len(changes)==112 and changes.notna().all().all()
    for label,d in changes.groupby(["source","day","order","state"]):
        v = d[["DG","CA3","gap"]]
        print(*label,v.mean().round(4).values,(v>0).sum().values)
    changes.to_csv("window_changes.csv",index=False,float_format="%.12g")
