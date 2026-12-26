"""Exploratory sensitivity to the first recorded date and to individual mice."""
import numpy as np
import pandas as pd
from scorelag import read, flips
from dates import windows


g = read("predictions")
rows = []
for model in ("early","test","pooled","slow","residual","joint"):
    x = windows(g[g.model==model])["high"].gap
    first = x.groupby("animal").first()
    later = x[x.groupby("animal").cumcount()>0].groupby("animal").mean()
    for label,v in [("all",x.groupby("animal").mean()),("first",first),("later",later),
                    ("change",later-first)]:
        drop = (v.sum()-v)/6
        rows.append(dict(model=model,dates=label,gap=v.mean(),positive=sum(v>0),
                         median=v.median(),drop_min=drop.min(),drop_max=drop.max(),p=flips(v)))
result = pd.DataFrame(rows)
result.to_csv("sequence.csv",index=False)
print(result.round(5).to_string(index=False))

# Regional comparisons restricted to paired assets, not all available shanks.
rows = []
for source in ["envelope","shanks"]:
    z = read(source)
    if source=="shanks":
        z["net"] = z.both-z.misaligned
    cols = ["beta","improvement"] if source=="envelope" else ["raw","both","net"]
    paired = z.pivot(index=["animal","date","asset"],columns="area",values=cols).dropna()
    for metric in cols:
        v = paired[metric].groupby(["animal","date"]).mean().groupby("animal").mean()
        effect = v.DG-v.CA3
        omit = (effect.sum()-effect)/6
        rows.append(dict(source=source,metric=metric,sessions=len(paired),CA3=v.CA3.mean(),
                         DG=v.DG.mean(),contrast=effect.mean(),positive=sum(effect>0),
                         omit_low=omit.min(),omit_high=omit.max(),p=flips(effect)))
p = pd.DataFrame(rows)
p.to_csv("matched.csv",index=False)
print(p.round(5).to_string(index=False))
