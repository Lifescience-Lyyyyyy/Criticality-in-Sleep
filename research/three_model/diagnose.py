"""Descriptive check of the precomputed state x window readout across animals."""
import json
import pandas as pd
import numpy as np

d=pd.read_csv("design.csv",dtype={"day":str})
a=pd.read_csv("animals.csv",dtype={"day":str,"window":str})
ids=["day","animal","area"]
g={r["id"]:r["gamma"] for r in json.load(open("triad.json"))}
r=d[(d.model=="obs")&(d.seconds==20)].copy()
r["rebound"]=[np.mean(g[i][2:4])-g[i][1] for i in r.id]
rebound=r.groupby(ids+["state"]).rebound.mean().unstack()
effects=a[(a.window=="shift")&(a.state=="state")&(a.area!="gap")]
for p in (5,10):
    q=effects[effects.order==p].set_index(ids)
    for k in ("obs","full","kernel","mean"):
        rebound[k+str(p)]=q[k]
assert rebound.notna().all().all() and len(rebound)==45
rebound.to_csv("interaction.csv",float_format="%.12g")
for (day,area),v in rebound.groupby(["day","area"]):
    print(day,area,len(v),"mean NREM/REM rebound",v.NREM.mean().round(3),v.REM.mean().round(3),
          "REM>NREM",sum(v.REM>v.NREM))
    for p in ("5","10"):
        y=v["obs"+p]
        print(p,"observed",y.mean().round(3),sum(y>0),"positive",
              "full/kernel/mean (prediction, MAE)",[(round(v[k+p].mean(),3),round(abs(v[k+p]-y).mean(),3))
                                                   for k in ("full","kernel","mean")])
