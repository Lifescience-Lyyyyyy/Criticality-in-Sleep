"""Allocate four factors symmetrically and check the three factors after centering."""
from itertools import permutations
import numpy as np
import pandas as pd
from score import allocate, CELLS, CUBE, FACTORS, contrasts
from score_center import read


def allocate4(y):
    out = np.zeros((len(y),4))
    for order in permutations(range(4)):
        i = 0
        for k in order:
            j = i | (8>>k)
            out[:,k] += (y[:,j]-y[:,i])/24
            i = j
    assert np.allclose(out.sum(1),y[:,-1]-y[:,0])
    return out


if __name__=="__main__":
    test = np.array([[int((i&10)==10) for i in range(16)]])
    assert np.allclose(allocate4(test),[[.5,0,.5,0]])
    frames = []
    for name in ("dg","dc","four"):
        data = read(name)
        f = data.loc[data["mask"].isin(CUBE)].copy()
        f["key"] = f["mask"] + ("1" if name=="dg" else "0")
        frames.append(f)
    full = pd.concat(frames,ignore_index=True)
    out = []
    keys = [f"{i:04b}" for i in range(16)]
    for (day,animal),group in full.groupby(["day","animal"]):
        for p in (5,10):
            y = group.pivot(index="cell",columns="key",values=p).loc[CELLS,keys].to_numpy()
            if not np.isfinite(y).all():
                continue
            for model,attr,total in [("joint",allocate4(y),y[:,-1]),("centered",allocate(y[:,::2]),y[:,-2])]:
                for label,r in contrasts(np.c_[total,y[:,0],attr]).items():
                    out.append(dict(day=day,animal=animal,order=p,model=model,target=label,
                                    total=r[0],residual=r[1],**dict(zip((*FACTORS,"between"),r[2:]))))
    d = pd.DataFrame(out)
    keys = ["day","order","model","target"]
    g = d.groupby(keys)
    summary = g[["total","residual",*FACTORS,"between"]].mean()
    summary["n"] = g.size()
    summary = summary.reset_index()
    print(summary[summary.target=="D"].round(5).to_string(index=False))
    for (day,p),q in d.query("target=='D' and model=='joint'").groupby(["day","order"]):
        print(day,p,"positive", (q[[*FACTORS,"between"]]>0).sum().to_dict())
    d.to_csv("four_animals.csv",index=False,float_format="%.11g")
    summary.to_csv("four_summary.csv",index=False,float_format="%.11g")
