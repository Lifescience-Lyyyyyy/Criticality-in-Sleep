"""Post hoc influence sensitivity. No refitting or model selection."""
import pandas as pd
import numpy as np
from scorelag import flips

s=pd.read_csv("stability.csv")
x=pd.read_csv("dates.csv").query("order=='high' and model=='reduced'")
keys=["animal","date"]
flags=set(s.loc[s.error_ratio>1.5,keys].itertuples(index=False,name=None))
print("Projected error > 1.5 times raw power",sorted(flags))
rows=[]
for label,omit in [("all",set()),("unstable",flags)]:
    m=s[~s.set_index(keys).index.isin(omit)].groupby(keys+["state"]).mean(numeric_only=True)
    for k in ["fixed","cos","refit_cos"]:
        z=m[k].unstack()
        u=(z.NREM-z.WAKE).groupby("animal").mean()
        rows.append(dict(sample=label,metric=k,dates=len(z),animals=len(u),delta=u.mean(),
                         positive=sum(u>0),p=flips(u)))
    for k,d in x.groupby("metric"):
        good=d[~d.set_index(keys).index.isin(omit)]
        u=good.groupby("animal").gain.mean()
        rows.append(dict(sample=label,metric=k,dates=len(good),animals=len(u),delta=u.mean(),
                         positive=sum(u>0),p=flips(u)))
out=pd.DataFrame(rows)
out.to_csv("influence.csv",index=False)
print(out.round(6).to_string(index=False))
