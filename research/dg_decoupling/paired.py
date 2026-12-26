"""Distinguish changes at 400 ms and 2–20 s and partition the lag contributions."""
import pandas as pd
import numpy as np
from scorelag import flips

KEY=["group","animal","date"]
coef=["sync","memory","own_r2","s_center","m_center","early_slow","early_tilt"]
t=pd.read_csv("observations.csv")
v=t.groupby(["state",*KEY])[coef].mean()
a=v.loc["NREM"]-v.loc["WAKE"]
b=pd.read_csv("persistence.csv").groupby(KEY).mean(numeric_only=True)
a=a.join(b.drop(columns=["memory"]))
a.to_csv("paired_dates.csv")
m=a.groupby(level=["group","animal"]).mean()
m.to_csv("paired_mice.csv")
r=[]
for g,q in m.groupby(level=0):
    print(g,"Joint change counts")
    for col in ["sync","s_center","early_slow"]:
        for k in ["own_r2","memory"]:
            print(col,k,sum((q[col]>0)&(q[k]<0)),len(q))
    for k in q:
        z=q[k]
        drop=(z.sum()-z)/(len(q)-1) if len(q)>1 else z
        r.append(dict(group=g,metric=k,n=len(z),mean=z.mean(),positive=sum(z>0),
                  negative=sum(z<0),low=drop.min(),high=drop.max(),p=flips(z) if len(z)>1 else np.nan))
u=pd.DataFrame(r)
u.to_csv("paired_summary.csv",index=False)
print(u.query("group=='test'").round(5).to_string(index=False))
