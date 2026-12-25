"""Use complete animal pairs for dense, short-window null and dentate-spike contrasts."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from score import CELLS, contrasts

if __name__=="__main__":
    data = pd.DataFrame(json.loads(Path("detail.json").read_bytes())).set_index("id")
    fits = pd.read_csv("detail_fits.csv").pivot(index="id",columns="order",values="d2")
    assert set(fits.index)==set(data.index)
    data = data.join(fits)
    data["cell"] = data.area+"_"+data.state
    vals = pd.read_csv("animals.csv").set_index(["day","animal","order","mode"])
    rows,events = [],[]
    for (day,animal),d in data.groupby(["day","animal"]):
        for p in (5,10):
            q = d.pivot(index="mode",columns="cell",values=p)[CELLS]
            meta = dict(day=day,animal=animal,order=p)
            for model,scales in [("dense",[120,60,20]),("null",[20,10,5,2])]:
                y = q.loc[[model+str(k) for k in scales]].to_numpy()
                if np.isfinite(y).all():
                    for k,v in zip(scales,y):
                        rows.append(dict(**meta,model="stationary" if model=="null" else model,scale=k,**contrasts(v)))
            z = q.loc[["ds","sham","ds20","sham20"],["DG_NREM","CA3_NREM"]].to_numpy()
            if np.isfinite(z).all():
                e,h,e20,h20 = z
                gap = lambda x:x[0]-x[1]
                events.append(dict(**meta,DG=e[0]-h[0],CA3=e[1]-h[1],event_gap=gap(e),sham_gap=gap(h),
                                   event_gap20=gap(e20),sham_gap20=gap(h20),
                                   D_change=gap(h)-gap(e),D_change20=gap(h20)-gap(e20),
                                   D_sham=vals.loc[(day,animal,p,"state"),"REM"]-gap(h),
                                   D_event=vals.loc[(day,animal,p,"state"),"REM"]-gap(e)))
    obs = pd.DataFrame(rows)
    ds = pd.DataFrame(events)
    for name,d,keys in [("detail",obs,["day","order","model","scale"]),("ds",ds,["day","order"])]:
        g = d.groupby(keys)
        summary = g.mean(numeric_only=True)
        summary["n"] = g.size()
        summary.reset_index().to_csv(name+"_summary.csv",index=False,float_format="%.12g")
        d.to_csv(name+"_animals.csv",index=False,float_format="%.12g")
    print(obs.groupby(["day","order","model","scale"]).D.mean().unstack().round(5).to_string())
    print(ds.groupby(["day","order"]).mean(numeric_only=True).round(4).to_string())
    print(ds.assign(pos=ds.D_change>0).groupby(["day","order"]).pos.sum())
    rates = pd.read_csv("event_rates.csv")
    rates["relative"] = rates.actual/rates.sham
    print(rates.groupby(["day","area"])[["relative","actual_b","sham_b"]].mean().round(4))
