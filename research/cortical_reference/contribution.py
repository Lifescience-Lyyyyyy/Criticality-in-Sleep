"""Audit which recordings contribute to changes in the auxiliary controls."""
import pandas as pd
x=pd.read_csv("matched_sessions.csv").query("window=='same'")
r=x.groupby(["animal","separate"])[["dg","ca3","across","within","between","delta"]].mean()
r.to_csv("localization.csv")
print(r.groupby("separate").mean().round(5).to_string())
s=r.delta.unstack()
print("Reduction relative to same neurons randomly reassigned")
for k in ["DG","CA3","both"]:
    d=s.neither-s[k]
    loo=(d.sum()-d)/(len(d)-1)
    print(k,d.mean(),sum(d>0),loo.min(),loo.max())
z=pd.read_csv("control_animals.csv")
p=z.pivot(index=["group","animal"],columns="condition",values=["r2","same","gap"])
out={}
for metric in ["r2","same","gap"]:
    for comparator in ["base","one","wrong"]:
        out[metric+"_vs_"+comparator]=p[(metric,"both")]-p[(metric,comparator)]
d=pd.DataFrame(out)
d.to_csv("added.csv")
print(d.round(5).to_string())
print(d.loc["staged_CA3"].drop("M01").mean().round(5))
