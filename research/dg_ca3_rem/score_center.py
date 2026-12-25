"""Paired assessment of subtracting each local 20 s mean, with frozen spectral masks."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from score import CELLS, contrasts

def read(name):
    rows = pd.DataFrame(json.loads(Path(name+".json").read_bytes())).set_index("id")
    rows["cell"] = rows.area+"_"+rows.state
    fits = pd.read_csv(name+"_fits.csv").pivot(index="id",columns="order",values="d2")
    assert set(fits.index)==set(rows.index)
    return rows.join(fits)


if __name__=="__main__":
    baseline = read("dg")
    centered = read("dc")
    original = {}
    for day,stem in [("first","pair"),("repeat","repeat")]:
        original[day] = pd.read_csv(stem+"_fits.csv").pivot(index="id",columns="order",values="d2")
    out = []
    for (day,animal,mask), d in centered.groupby(["day","animal","mask"]):
        after = d.set_index("cell").loc[CELLS,[5,10]].to_numpy()
        if mask=="linear":
            before = original[day].loc[[animal+"_"+c+"_matched" for c in CELLS],[5,10]].to_numpy()
        else:
            before = baseline.loc[[day+"_"+animal+"_"+c+"_"+mask for c in CELLS],[5,10]].to_numpy()
        for j,p in enumerate((5,10)):
            if np.isfinite(np.r_[before[:,j],after[:,j]]).all():
                x,y = contrasts(before[:,j]),contrasts(after[:,j])
                out.append(dict(day=day,animal=animal,mask=mask,order=p,before=x["D"],after=y["D"],
                                difference=x["D"]-y["D"],NREM=y["NREM"],REM=y["REM"],DG=y["DG"],CA3=y["CA3"]))
    obs = pd.DataFrame(out)
    rows = []
    for (day,mask,p),q in obs.groupby(["day","mask","order"]):
        v = q.difference.to_numpy()
        loo = (v.sum()-v)/(len(v)-1)
        rows.append(dict(day=day,mask=mask,order=p,n=len(v),before=q.before.mean(),after=q.after.mean(),
                         difference=v.mean(),positive=int((v>0).sum()),loo_min=loo.min(),loo_max=loo.max(),
                         NREM=q.NREM.mean(),REM=q.REM.mean(),DG=q.DG.mean(),CA3=q.CA3.mean()))
    summary = pd.DataFrame(rows)
    print(summary.round(4).to_string(index=False))
    obs.to_csv("centered_animals.csv",index=False,float_format="%.11g")
    summary.to_csv("centered.csv",index=False,float_format="%.11g")
